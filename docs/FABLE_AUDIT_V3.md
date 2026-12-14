# Fable Audit v3: Gate 1 Diagnosis — Pen-Lifts, Joint Prefix Attention, Style Supervision & Parallel Modal Wave

# Audit: Gate 0 PASS / Gate 1 FAIL (r2_abs)

Gate 0 is a genuine pass: the logit-normal→uniform fix is the textbook result for 1-D-ish stroke flows (logit-normal starves exactly the endpoints where pen/geometry commit). Gate 1 failed for two *separable* reasons, both diagnosable from your own numbers: `cfg_style=1.0` and `1.5` give **identical** Writer Top-1 (10.7%), so the style path contributes nothing; and 42% CER on a phrase rendered as one wire means coordinates are mostly right and **only the pen channel is broken**.

---

## (1) Missing pen-lifts — the fix

**Why the factorized BCE dies.** The head is trained on $x_t$ for $t\sim U[0,1]$. For $t<0.5$ the lift position is unidentifiable, so the Bayes-optimal output is the marginal $\pi\approx0.09$ at every token. The averaged loss teaches it to hedge: at $t=1$ it still emits $p\in[0.2,0.4]$ smeared over the 2–3 tokens around each boundary (boundary jitter from r2_abs retokenization), and $\max p<0.5\Rightarrow$ zero lifts. Confirm in 60 s: dump $\bar p$ at $x_1$ and `frac(p>0.5)`; I predict $\bar p\approx0.09$, frac $\approx0$.

**Three candidates, ranked:**

| Design | Resolves blur? | Cost | Verdict |
|---|---|---|---|
| **Joint FM on $m\in\{-1,+1\}$ as 4th channel** | Yes — the ODE *commits* a bimodal 1-D marginal by $t\to1$ (sign is a flow-consistent discrete decision, coupled with the $\Delta x$ jump in the same velocity field) | Free | **Primary** |
| $t^2$-weighted BCE + pos_weight | Partially — removes low-$t$ hedging but pos_weight $=(1-\pi)/\pi\approx10$ shifts logits by $\ln10$, so $\tau=0.5$ is now wrong; fires *too many* | Free | Fallback |
| Clean BCE head on $\hat x_1$ | Yes, but 1 extra forward pass and no joint coupling | ~1 step | Good baseline |

**Exact design (A\*):**
- Target channel $m^\*_i=+1$ if move else $-1$, **no dequantization noise** (FM only needs a well-defined $u_t=x_1-x_0$; it does not need $p_1$ to have a density). Noise $U(-0.1,0.1)$ only if you later see ringing.
- Loss: $\mathcal L=\lVert v_{xy}-u_{xy}\rVert^2+\lambda_m\lVert v_m-u_m\rVert^2$, $\lambda_m=3$ (positives are 9%; unscaled the channel loss is ~5% of total and gets ignored).
- Decode: $\text{move}_i=\mathbb 1[x_1^{m,i}>0]$. No threshold calibration, no pos_weight.
- Keep the BCE head as **auxiliary** on $\hat x_1=x_t+(1-t)v_\theta$ with weight $t^2$ (free signal, acts as a denoised classifier), threshold $\tau=\pi$ not 0.5 if you ever use it standalone.
- **Two hard decode constraints** (cheap, immediate CER gain even before retraining): (a) force move=1 when $\lVert\Delta p_i\rVert>3\cdot\text{median}\lVert\Delta p\rVert$ (a 9-cm "connecting wire" is never ink); (b) the duration head already aligns tokens to characters — force move=1 on the first token of the character following a `space`.

**Spaces:** no explicit inter-word move tokens needed. A lift *is* the space in BRUSH; the alignment constraint (b) above supplies the supervision for free. Add inter-word tokens only if constraint (b) misfires >10% on val.

Report `lift_rate@x1` (target 0.09±0.02) as a Gate 1 gating metric alongside CER.

---

## (2) Weak writer style transfer — the fix

All three suspects are real; (i) is fatal on its own.

**(i) static_reference = no style.** One linear `ref_kv` over raw $(x,y,m)$ triplets is a bag of coordinates; slant, x-height, curvature need ≥2 layers of mixing to even exist as features. **Fix: full joint attention, prefix-LM mask.** Concatenate $[\text{ref}_{1..R};\ \text{tgt}_{1..L}]$, ref tokens get $t{=}1$ embedding (clean), mask: ref→ref, tgt→ref∪tgt, ref↛tgt. Loss only on tgt. This is what "in-context" has to mean; cross-attention onto a shallow encoder is the ablation, not the main arm. Raise ref window **128→384** (K=5 refs, ≥2 full phrases).

**(ii) FactorizedStyleEncoder collapse.** `cos_sim=-0.036` across *writers* with Top-1≈chance is the positive-cone/dead-direction signature you already solved once. Apply the same fix: attentive pool → **BatchNorm1d BNNeck (affine=False)** → $s_{global}\in\mathbb R^{128}$, then
- **Writer-ID ArcFace** on 135 train writers: $s{=}30,\ m{=}0.3$, weight 0.5. Train-writer Top-1 should exceed 90% within 2k steps; if it doesn't, the encoder, not the DiT, is the bug.
- **SupCon** across the K refs of the same writer in-batch ($\tau{=}0.1$, weight 0.2) — this is what generalizes to unseen writers; ArcFace alone overfits IDs.
- **Moment loss weight 0.0→0.3**: regress slant, x-height ratio, mean speed, lift-rate from $s_{global}$ *and* penalize the same moments on $\hat x_1$ vs reference (differentiable, closes the 7° slant gap directly).

**(iii) Budget.** flow=0.69 at 7.4 epochs is undertrained; the Gate 0 model saw 600 steps on 64 samples, i.e. ~1000× more passes per sample. At 10.6 it/s: **12k steps = 19 min**, depth 6→8 (18M params; expect ~9 it/s, still <25 min).

**Dual CFG.** Independent dropout $p_{text}=p_{style}=0.1$, $p_{both}=0.05$. Decode $v=v_\varnothing+s_T(v_{T}-v_\varnothing)+s_S(v_{T,S}-v_{T})$. Sweep $s_S\in\{1,2,3,5\}$ at $s_T=1.5$ *only after* (ii) passes its 90% train-writer check — sweeping CFG on a dead style vector is how you got two identical 10.7%s.

**Expected:** unseen Writer Top-1 10.7%→45–60% from (i)+(ii); >65% needs the longer budget or LoRA-4.

---

## (3) Next Modal wave — 6 arms, 8k steps each (~12.5 min, parallel)

Common base **F** = r2_abs · uniform t · joint-FM pen channel ($\lambda_m{=}3$) · joint prefix attention · ref=384 · BNNeck+ArcFace+SupCon · moments 0.3 · dual-CFG dropout · d=384 depth 8 · bs 64 · eval 225 queries, $s_T{=}1.5$, $s_S\in\{1,3\}$.

| Arm | Delta from F | Hypothesis tested |
|---|---|---|
| **W1** | F | Does the full fix break Gate 1? |
| **W2** | F, pen = BCE-on-$\hat x_1$ ($t^2$, $\tau{=}\pi$) | Pen encoding: joint FM vs clean classifier |
| **W3** | F, **R1** (relative deltas, same pen channel) | R2 vs R1 — the paper's core claim |
| **W4** | F, static_reference cross-attn + 2-layer ref encoder | Joint attention vs cross-attention |
| **W5** | F, init from synthetic-Bezier pretrain (2k synth + 6k real) | Synthetic pretraining |
| **W6** | F at K=1 vs K=5 refs; **+ post-hoc LoRA-4** (r=4, 200 steps × 15 writers ≈ 3 min) on W1 checkpoint | K-shot ICL vs LoRA |

**Gate 1 pass on W1:** CER<30% (unseen<40%), unseen Writer Top-1>45%, `lift_rate@x1`∈[0.07,0.11], slant err<3°. **Kill rule:** if W1 train-writer ArcFace Top-1<90% at step 2k, stop the wave — the style encoder is still collapsed and W3–W6 will all inherit it.

Decision tree: W2≈W1 ⇒ pen encoding is a non-finding, drop it from the paper; W3 within 3 CER of W1 ⇒ R2's value is in *writer* metrics not CER, reframe; W4 ≫ worse ⇒ joint attention is the ICL result.
