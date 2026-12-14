# Fable Audit v4: Wave 1 Complete Synthesis & Champion v2 Design

# Wave 1 Audit — BRUSH 8-arm

## 0. Sanity flags before interpretation

- **Statistical power.** 225 queries / 15 writers. Binomial SE on Top-1 at p≈0.4 is √(0.4·0.6/225)=3.3 pts, but queries cluster within 15 writers, so effective n is lower. w5's +16.0 (~4.8σ nominal) is real; w4's +8.8 (~2.7σ) and w7's +7.1 are likely real but need writer-level bootstrap CIs. CER differences <1.5 pts (w7 21.61 vs w1 21.74) are **noise** — do not declare w7 "best overall" on 0.13 pts.
- **exp_001 MDN at CER 93.65% / cos 0.074 is a failed run, not a baseline.** Either MDN collapse or undertrained. Report it as "did not converge" or rerun; it cannot anchor paper claims.
- **Representation dominated architecture.** r1_abs arc-length (58.5%) vs r2_abs (21.7%) with identical DiT is a 2.7× CER gap — the single largest effect in the study. Jitter on dense polylines = per-point FM noise not integrated; r2 is the only valid substrate going forward.
- **Pen head.** Clean BCE: lift=0.0054 (collapsed); joint-FM m∈{−1,+1}, λ=3: lift=0.1075. The t²-weighted BCE sees ~zero gradient near t=1 where pen state must be decided. Settled.
- **Generalization is not the problem.** seen/unseen CER ratio r=1.48 (w1), 1.45 (w5) ≡ oracle r=1.45. The unseen gap is entirely inherited from the recognizer. Everything below is about **base fidelity**, not writer generalization.

## 1. The two surprises

Both share one mechanism: **the reference pathway is gradient-starved by text conditioning.** Text is a low-entropy, high-reward signal; at 8k steps the denoiser learns to satisfy the FM loss from text alone and treats the 384 reference tokens as noise. CFG then has nothing to amplify: cfg_style scales (ε_cond − ε_uncond), and if the ref pathway is weak that difference is small and noisy — exactly why w1's Top-1 rises only 17.8→31.6 while CER degrades.

**w5 synth pretrain (+16.0 Top-1 with 6k real steps, i.e. fewer real steps than w1).** Synthetic kinematics have *orthogonal* style factors (slant, scale, speed, pressure) with zero content/style coupling, so during the first 2k steps the only way to reduce loss is to read the reference. That installs a functioning ref→style route before real data arrives; real BRUSH then fine-tunes it rather than failing to discover it. Writer count (135) is nearly irrelevant — what matters is **factor disentanglement**, not identity cardinality. Evidence: Top-1 +16 pts, cos +0.044, EER −5.2, yet CER +0.6 (within noise) → the gain lives entirely in the style channel. Prediction: 2000 synth writers helps slightly; 135 writers with *wider factor ranges* helps more.

**w4 static_ref (+8.8 Top-1, 2× faster).** Prefix-LM joint attention lets every stroke token attend token-wise to raw reference strokes — a **local copy path** that encodes geometry, not writer identity, and competes in the same softmax with text and noisy stroke tokens. The 4-layer StyleEncoder imposes an information bottleneck: it must pool to global descriptors (slant_err 4.88 vs 5.67 is the tell), and its gradients are dedicated to style rather than shared with denoising. Compute: joint attention is O((N+384)²) vs cross-attn O(N·M) — the 2× is free. Cost: CER at cfg_style=3 is 25.74 vs 23.65 — the bottleneck slightly starves local shape fidelity under aggressive style guidance. At cfg_style=1–2 the CER penalty is ≤1.3 pts (noise-level).

**Corollary:** w5 and w4 fix the same failure by different routes (curriculum vs. architecture). They should be approximately additive — this is the Champion v2 hypothesis.

## 2. Remaining bottlenecks (CER 21.6% vs 5.44%; slant 4.8°)

Ordered by expected CER recovery:

1. **Training budget.** 8k×64 = 512k samples through an 18.5M DiT. FM models of this size typically need ≥50k steps; we are on the steep part of the curve. w5 matching w1's CER with 6k real steps suggests the ~22% plateau is partially *decode*-limited (see 2–3), but steps are still the cheapest lever. Target 12–14k in the 30-min budget with static_ref's 2× saving.
2. **Duration predictor.** Unmeasured. Compute CER | oracle duration vs predicted. If the gap exceeds 3 pts, add duration to the Champion (classifier-free predicted-length jitter at train time, or condition on ref-estimated chars/sec).
3. **Decode.** Zero guardrails, no EMA, Euler. EMA (β=0.999) alone is routinely worth 1–3 CER pts in FM. Heun or 2× ODE steps; pen binarization threshold swept on val (tau=0.09 was tuned for BCE, not for m∈{−1,+1}).
4. **cfg calibration.** cfg_text=1.5 was never swept. cfg_style>1 monotonically costs CER in every arm (w1: 21.74→23.65). Use **guidance-interval** style CFG: apply cfg_style only for t∈[0.2,0.8] where global style is set, cfg_style=1 at the ends where fine content is resolved. Expect to hold Top-1 at the cfg=3 level with CER at the cfg=1 level.
5. **Slant 4.8°.** Static ref already helps; LoRA K=10 reaches 4.01°. Add shear augmentation on reference with a slant-prediction auxiliary head on the StyleEncoder (explicit moment supervision). Oracle slant_err is unmeasured — report it.
6. **LoRA plateau.** Top-1 ≈ 50% from K=1 to K=25 and K=1 CER 30.2% (overfitting a single sample) → the ceiling is the adapter budget (rank 4, 100 steps, no prior), not K. Fix: rank 8, 200 steps, L2 prior toward zero scaled 1/K, lr 1e-3, early-stop on held-out exemplar. ICL non-monotone in K (K=10: 21.5, K=25: 23.2) implies ref context truncation at 384 tokens — K=25 should be sampled/cropped, not truncated.
7. **Writer Top-1 90.3% oracle vs 47.6% ours** — the largest absolute gap. Expected recovery from synth+static_ref stacking and item 4; the remainder is capacity.

## 3. Champion v2 (single ~28 min L40S run)

```
data: r2_abs | pen: joint-FM m∈{-1,+1} λ=3 | heads: BNNeck+ArcFace+SupCon+Moments(+slant aux)
char_dropout=True (w7) | character-conditional duration head w/ ±10% length jitter
style: static_reference=True, 4-layer StyleEncoder, ref_tokens=384, ref shear aug ±8°
curriculum: 3k steps synth (2000 writers, widened factor ranges) → 9k steps real BRUSH = 12k total
batch 64, AdamW lr 3e-4 cosine, warmup 500, EMA 0.999 (eval EMA weights)
decode: Heun 2× steps, guidance-interval cfg_style on t∈[0.2,0.8]
eval grid: cfg_text∈{1,1.5,2} × cfg_style∈{1,1.5,2,2.5,3}; sweep pen tau on val
diagnostics: CER|oracle duration, oracle slant_err, writer-level bootstrap CIs (1000×)
```

Est. wall-clock: 920s/8k static_ref ⇒ ~1,400s for 12k + ~250s synth overhead + EMA ≈ 28 min.

## Wave 2 (2 arms + post-hoc)

- **Arm A:** Champion v2 as above (static_ref).
- **Arm B:** Champion v2 with `static_reference=False` (Prefix-LM joint attn), **matched wall-clock** (≈7–8k steps) *and* a second eval at matched 12k steps if budget allows. This separates "static_ref wins because it's better" from "static_ref wins because it's cheaper."
- **Post-hoc, both arms:** K∈{1,3,5,10,25} ICL vs LoRA-8/200-step/prior, on val **and** frozen 20-writer test. Test touched exactly once; **pre-register** the selection rule now: pick the arm by val CER at the (cfg_text, cfg_style) that satisfies Top-1≥45%, breaking ties by EER. Report test numbers only for the pre-selected config.

Pass criteria for declaring Champion v2: val CER ≤ 18%, Top-1 ≥ 55%, slant ≤ 4.3°, with test within the val 95% CI.
