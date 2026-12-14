# Phase 3 Blueprint — StrokeFlow-IC v3 vs. IAM SOTA

## 0. Premises I will hold you to

- **Compare only against numbers you reproduce** with official weights on `test_word_IAM.pt`. InkSpire's HWD 0.62 is 3.4× below DiffusionPen under a protocol we can't inspect — treat as unverified. Beating ΔCER = 0.01 is oracle-noise; realistic headline is **ΔCER ≤ 0.02–0.03, HWD < DiffusionPen/Emuru at K≥5, best Writer-ID at K≥15**.
- ΔCER = CER(gen) − CER(real) in absolute points, same TrOCR, same 64-px preprocessing, bootstrap CIs over 161 test writers.
- IAM refs are *images*; we eat strokes. Test-time path: **TrOCR(ref) → InkSight `d+t` → smooth/resample → model**. No GT transcripts of style refs → parity with image-only baselines. Derender noise is now *our* system's noise and must be trained for.

## 1. Battlefields and traps

| Setting | Odds | Why |
|---|---|---|
| IAM K=1 | **Lose** | One derendered word; DiffusionPen is native to the pixel domain. Report, don't headline. |
| IAM K=5 | Contested | Need ΔCER ≤ 0.03, HWD ≤ 2.0 with AMR. |
| IAM K=15 | Favorable | Stroke space captures slant, loop topology, stroke order; Char-RAG starts paying. |
| K=25–50 | **Our turf** | DiffusionPen *averages* a fixed style vector (variance shrinks, information doesn't grow); Emuru is bounded by one reference-image context. Char-RAG + prior-regularized LoRA make information *and* adaptation scale with K. The paper figure is a monotone curve vs. flat baselines. |
| BRUSH test | No competitor | Internal progress only. |

**Traps**
1. **Rendering cosmetics:** HWD's font-trained backbone is sensitive to stroke width/edge profile; 1-px AA polylines sit off the IAM manifold — expect +1–2 HWD from cosmetics alone.
2. **Preprocessing parity:** render through DiffusionPen's exact loader (resize, padding, grayscale). A different binarization is a silent offset.
3. **Reward hacking:** never evaluate with any HTR used in a training loss.
4. **Vocabulary:** IAM digits/punctuation absent from BRUSH → garbage → CER blowup. Derendered IAM-train fixes this.
5. **Writer-ID:** follow DiffusionPen's protocol exactly (classifier on real test-writer words, evaluated on generated).

**Appearance-Matched Renderer (AMR)** — parameters from the K ref images only, deterministic, tuned on IAM-*train* writers, frozen before test:
- Nib width `w₀` = median 2·distance-transform at the skeleton of the Otsu ink mask.
- Velocity modulation `w(s) = w₀(1 + β(1 − v̂(s)))`, β = 0.3 fixed (faster → thinner/lighter). No synthetic pressure — derendered data has none.
- Ink darkness sampled per stroke from the ref ink-pixel histogram; background mean/std from non-ink pixels.
- Edge PSF: Gaussian σ from mean edge-spread width across ink boundaries (~0.6–1.0 px).
- Grain: additive Gaussian matching background std. **No copying ref pixels/textures** — that would be cheating.
- 4× supersampled Skia/Cairo polylines, downsampled. Always report raw *and* AMR. **Sanity:** AMR applied to real derendered IAM-train trajectories must get HWD-to-real ≤ 0.5; otherwise the renderer, not the model, is the bottleneck.

## 2. Root-cause attack on the 7.65-pt gap

Hypothesized decomposition (verify in 3.0 by stratifying CER by writer style-distance, error type, and vocabulary): style generalization failure from 135 writers ≈ 3–4 pts; no legibility pressure + sampler drift ≈ 2 pts; repeated-char skips/dups ≈ 1–1.5 pts (measure insertion/deletion rate on repeated-char words); vocabulary/length the rest.

**U1 — Data ×15–20 (highest EV).** Derender IAM-train (~50k words/339w) and CVL (~99k/310w); IMGUR5K is stretch only (weak uploader-level writer labels, dirty backgrounds, <40% expected yield). **Per-word gate, all must pass:** (i) TrOCR on AMR-rendered trajectory vs GT: CER < 15%; (ii) coverage ≥ 85% of ink-skeleton pixels within 2 px of rendered stroke; (iii) precision ≥ 85% of rendered pixels within 2 px of dilated ink mask (kills hallucinated strokes); (iv) path-length / skeleton-length ∈ [0.8, 1.4]; (v) stroke count ≤ 2.5× char count (fragmentation). Writer kept only with ≥ 20 passing words. Expect 55–70% yield. *Is InkSight clean enough?* Spatially yes; temporally approximate (human-like order, but split/merge errors and jitter). Treat ordering as a weak label: `DerenderingNoiseAugmentor` on BRUSH (random stroke splits/merges, 0.5–1 px jitter, resampling) teaches the model these are nuisance variables. Savitzky–Golay smoothing (window 5) on all derendered refs, train and test. Curriculum: mixed corpus, then final 15% of steps on BRUSH + IAM-derendered only.

**U2 — Model** 18.8M → ~45M (d=512, L=12, h=8) **only if U1 passes**; on 135 writers it overfits. `max_ref_len` 1024 with Char-RAG pre-selection of the top-15 words — not a hierarchical encoder.

**U3 — Text alignment.** Char embedding ⊕ absolute `char_index` ⊕ occurrence-index ("2nd l") ⊕ word-boundary tokens, plus a monotonic alignment prior (Gaussian bias on cross-attn logits, center ∝ normalized arc length). Cheap, directly targets collapse.

**U4 — Legibility loss on x̂₁.** With `x_t = (1−t)x₀ + t·x₁`, `x̂₁ = x_t + (1−t)·v_θ` is linear in v_θ — clean and differentiable on `r2_abs`; pen-state via sigmoid + straight-through. Rules: only t ∈ [0.6, 1]; enable after 60% of training; λ ramped to ≤ 0.1 of flow loss; separate grad-clip; monitor with a *second* held-out online HTR and TrOCR. Failure signature: train-HTR CER drops while held-out CER doesn't → adversarial strokes → cut λ or drop. **Try first at zero training cost:** CTC-gradient guidance on the last 40% of ODE steps, same evaluation discipline.

**LoRA fix.** (a) Target only style-cross-attn K/V + out-proj, not all QKV. (b) Prior-regularized: `L = flow(refs) + α‖ΔW‖² + MSE(v_adapted, v_frozen)` on random synthetic text under the refs' style tokens (anchors legibility). (c) K-gated: no LoRA for K < 10; steps = 20·K; LR 5e-5. (d) Leave-one-ref-out reconstruction CER for early stop. (e) Smoothed refs + augmentor so it stops learning derender jitter. Target: never worse than ICL at any K; ≥ +5 pts Writer-ID at K=25.

**Char-RAG ICL.** Greedy weighted set-cover over target chars ∪ bigrams (inverse-frequency weights); fill remaining slots with style-diverse refs (max pairwise distance in style-token space) to avoid variance collapse.

**REJECT:** dual image+stroke reference encoder (doubles design surface; derender path is the one-ring solution), hierarchical ref encoder, GAN/RL on strokes, training our own derenderer, synthetic pressure, > 55M params, FID as headline, IMGUR5K before IAM+CVL gates pass.

## 3. Execution and kill-gates (L40S ≈ $1.95/h)

| Stage | Work | GPU-h / $ | Go / No-Go |
|---|---|---|---|
| **3.0 Harness** | DiffusionPen + Emuru official weights → K=1/5/15 on test split; TrOCR ΔCER, HWD, Writer-ID. v2 via TrOCR→InkSight→v2, raw + AMR. Error-type stratification. | 2–3 / $6 | Reproduce DiffusionPen within ΔCER ± 0.015, HWD ± 0.3 of 2.13; AMR-on-real HWD ≤ 0.5. **Fail → fix harness; nothing proceeds.** |
| **3.1 Derender** | IAM-train + CVL on 8 parallel L40S (batched); filter renders on M4. | 8–12 / $20 | Yield ≥ 55%; ≥ 280 IAM + ≥ 250 CVL writers survive; 3k-step v2 continuation on mixed data improves IAM K=5 ΔCER ≥ 3 pts with BRUSH CER regression ≤ 1 pt. **Fail → tighten filters / drop CVL; if IAM alone fails, U1 is dead → pivot to U3+U4 only.** |
| **3.2 Train** | v3 main (45M, ~150k steps, ~12 h); ablations at 18.8M × 3 h: A data-only, B +U3, C +U4. | ~21 / $41 | At 40% of main run BRUSH CER ≤ 10% else kill. U4 kept only if ≥ 2 pts CER gain under *held-out* HTR with HWD regression ≤ 0.1. U3 kept if repeated-char error rate halves. |
| **3.3 Head-to-head** | K ∈ {1,5,15,25,50}, ICL vs ICL+LoRA, 3 seeds, 161-writer bootstrap, raw + AMR. | 3–4 / $7 | **Success:** K=5 ΔCER ≤ 0.03 & HWD < 2.0; K ≥ 15 ΔCER ≤ 0.02, HWD < Emuru, Writer-ID > both baselines; monotone K-curve where baselines are flat. |

**Total ≈ 35–40 GPU-h ≈ $70–80.** Over budget → main model 35M, ablation C at 1.5 h, IMGUR5K already excluded.

**Honest forecast:** K=1 loses. K=5 is a coin-flip on HWD, likely win on ΔCER vs DiffusionPen. K ≥ 15 wins Writer-ID and HWD *if* AMR passes its sanity gate. ΔCER parity with InkSpire at best — the defensible claim is the scaling curve, not the single-shot number.
