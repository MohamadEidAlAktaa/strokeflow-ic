# Fable Audit v2: EXP-002_r2 Post-Mortem & Parameterization Overhaul

# EXP-002_r2 Audit

## (1) Diagnosis ranking

The sample signature — jagged, drifting, no letters — is the fingerprint of **Gaussian noise passed through a cumulative-sum integrator**. If per-token deltas are i.i.d. noise with std σ, the integrated path is a random walk with position error σ√n (√174 ≈ 13× for R2, √695 ≈ 26× for R1) and locally jagged (independent increments). Writer Top-1 = 8.7% vs chance 1/15 = 6.7%, cos_sim < 0, CER > 100% (HTR hallucinating insertions on noise): the model is emitting ~noise. Ranking:

1. **(c) × (a) jointly, as one failure.** 190 steps at 0.23 epochs is pre-learning for any DiT; but (a) guarantees that even at convergence the geometry channels carry no signal. With x_t = (1−t)x_0 + t·x_1, x_0 ~ N(0,I), target v = x_1 − x_0. For a channel with σ_data ≈ 0.05, the data's variance share is σ²/(σ²+1) ≈ 0.25%. The minimizer collapses to the data-blind predictor v̂ ≈ −x_t/(1−t) (assume x_1 ≈ 0), whose loss is near zero — your smoothly falling flow loss (1.48 → 0.56) is almost entirely this trivial fit on the pen channel plus denoising-of-pure-noise elsewhere. **Loss going down was not evidence of learning.** Always log per-channel flow loss relative to that data-blind baseline.
2. **(b) Delta parameterization in non-AR FM.** Independent structural error. In AR models each step conditions on the realized previous position, so error is corrected; in non-AR FM all n tokens are decoded jointly and nothing reads back the integrated position. Any token-wise residual error e_i gives position error Σe_i — unbounded in n, and ODE discretization error (Euler, few steps) is itself a per-token perturbation that gets integrated. Deltas also make the heavy-tailed move jumps (|Δ| ~ 1–5 x-heights) sit in the same channel as draw steps (~0.05), so after z-scoring the draw geometry is again compressed to ~0.02σ. This is fatal for R1 (39.5 tok/char) and bad for R2.
3. **Bug you missed: seq = 896 for a representation with p95 = 223.** You pad ~4× (and ref+target concatenation presumably). If pad tokens enter the flow loss unmasked, the dominant target is "output zero" — another reason loss fell. Check `mask` is applied in *both* the flow MSE and the pen/position/duration heads. Also verify the oracle HTR consumed R2 outputs in its training format (arc-length resampled R1-style points); if it was trained on R1 and fed Bézier control points, CER is meaningless regardless.
4. **(d) is real but secondary.** Shared continuous RoPE across ref‖target means the model must learn "offset ≥ L_ref means other sequence" — fixable, not causal. Joint drop prevents independent text/style guidance. Uniform t wastes capacity at t≈0,1. None produce squiggles on their own.

## (2) Parameterization and normalization

**Rule: in non-AR FM, every channel must be (i) locally decodable without integration, (ii) bounded or light-tailed, (iii) unit-variance after a fixed train-set affine map.**

**Coordinates (R1 and R2): absolute, de-trended, standardized.** Let the phrase have C characters, token i ∈ [0, N). Define the writing-progress ramp with empirical mean advance w̄ (x-heights/char from BRUSH train; compute it, likely ≈ 0.9–1.1):

- x̃_i = (x_i − (i/(N−1))·C·w̄) / s_x,  ỹ_i = (y_i − μ_y)/s_y

where s_x, s_y, μ_y are train-set statistics of the residual. The linear ramp removes the only part of x that grows with sequence length; residual x has std ~O(1 x-height) regardless of phrase length, so standardization is stable from 5 to 40 chars. Position error is then O(σ_token) with no √n factor, and the baseline drift metric (moment_err 0.426) collapses by construction. Keep (dx, dy) only as an **auxiliary consistency loss**: L_smooth = mean‖(x̂_{i+1} − x̂_i) − (x_{i+1} − x_i)‖² on pen-down pairs, weight 0.5 — this restores local smoothness that pure absolute MSE under-penalizes. Do not integrate at inference.

**R1 token: [x̃, ỹ, pen]**, pen ∈ {−1, +1} (already unit-variance; drop λ_p to 1 or move pen to a separate BCE head on x_1-prediction and exclude it from flow). Threshold at 0 at inference. Pen-up tokens have valid absolute positions, so the "jump" is no longer a heavy-tailed channel — it is just the next endpoint.

**R2 token (per G1 cubic segment ending at p3): [x̃₃, ỹ₃, c₁ᵘ, c₁ᵛ, c₂ᵘ, c₂ᵛ, move]**. Replace (alpha, beta, cos, sin) — alpha/beta are heavy-tailed lengths — with **chord-frame shape coordinates**: let chord d = p3 − p0, L = |d| + ε, frame (û = d/L, v̂ = û⊥). Then c₁ = R(û)ᵀ(h₁ − p0)/L and c₂ = R(û)ᵀ(h₂ − p3)/L. These are scale- and rotation-invariant, bounded roughly in [−0.5, 1]×[−0.6, 0.6] for G1 fits with ε = 0.02, and encode tangent direction implicitly (c₁ ∝ (cos, sin) of the handle relative to chord). G1 continuity is recovered at decode by averaging the two tangent directions at each joint. For move tokens, set c₁ = c₂ = 0 and **mask them out of the loss** (shape of a pen-up segment is unobservable). Standardize all six geometry channels per channel over masked train tokens; store μ, σ with the dataset artifact and assert at load time that z-scored train batches have |mean| < 0.05, |std − 1| < 0.1.

If you must keep any delta-like channel (e.g., duration), compress: g(d) = sign(d)·log(1 + |d|/s), s = median pen-down value, then z-score.

**Flow details**: t ~ logit-normal (sigmoid of N(0,1)); independent condition drops p_text = p_style = 0.1 so you can do dual CFG v = v_∅ + s_t(v_text − v_∅) + s_s(v_text+style − v_text); RoPE positions restart at 0 for the target and add a learned 2-way segment embedding (or 2-axis RoPE over (segment, pos)). Use cfg = 1.0 for the sanity milestone — guidance on an untrained model only amplifies noise.

## (3) Fast-iteration recipe (M4 Pro MPS)

Budget: 3.4 s/step now; target ≤ 0.4 s/step.

1. **Precompute both representations once** to float16 memmaps (R2: 33,597 × 256 × 7 ≈ 60 MB). Bézier fitting ≈ 60 ms/phrase ⇒ 34 CPU-min, ~4 min across 10 cores via `multiprocessing`. Saves 1.9 s/step (56%).
2. **Length caps**: R2 target 256 (p95 = 223, drop/crop the 5% tail), style ref 128 (random contiguous window — style is local; a full ref is not needed). Total L = 384 vs 896: attention FLOPs ↓ 5.4×, MLP ↓ 2.3×. R1: target 1024 is unavoidable for 3,000-step budgets; downsample arc-length step 0.05 → 0.10 for the sanity run (≈350 tok) and re-enable 0.05 only for the final ablation.
3. **Compute**: `F.scaled_dot_product_attention` (fused on MPS), fp16 autocast, no torch.compile. Sanity model: dim 384 / depth 6 / 6 heads (~11M); batch 48. Expected ≈ 0.3–0.4 s/step ⇒ 1,800–2,500 steps in 12 min, 2.6–3.5 epochs.
4. **Gate 0 — overfit test (3 min, before anything else)**: 64 fixed samples, 300 steps, sample with 50 Euler steps, cfg 1. Require per-channel flow loss < 0.1× data-blind baseline and CER < 0.15 on those 64. Any failure here is a pipeline bug (masking, de-normalization, decode), not a modeling question.
5. **Gate 1 — milestone**: full train 2,000 steps, eval 150 val queries, 50 Euler steps, cfg ∈ {1.0, 2.0}; resample R2 outputs to the oracle's arc-length format before HTR. Pass: CER < 0.35, Top-1 > 0.35. Dump audit grid + endpoint drift metric every 250 steps.
6. Only then run EXP-002 R1 vs R2 and EXP-001 MDN with identical normalization artifacts; compare against the oracle ceiling (CER 5.46%, Top-1 84.1%) with 95% CIs on 800 queries.

Expect the R2 4× compression to pay off exactly here: at fixed wall-clock it sees ~4× more epochs than R1, and absolute-coordinate parameterization removes R1's 26× drift penalty, so the R1 vs R2 comparison finally measures representation rather than integration error.
