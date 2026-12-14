# Final Peer Review: StrokeFlow-IC

## 1. Verdict on Core Hypothesis

**Refined, not confirmed as stated.** The evidence decisively supports the stroke *representation* claim and supports a sample-efficient vector model; it does not yet support "most sample-efficient path" relative to raster diffusion.

- **R2 vs R1.** At matched 8k steps / ~18.5M params, `r2_abs` (`w1_base`) reaches 21.74% CER vs 58.51% for arc-length `r1_abs` (`w3_r1_abs`); Top-1 31.6% vs 14.2%. A 37-pt gap is far outside plausible seed variance, making the G¹ chord-frame cubic Bézier the program's largest architectural win. Caveat: `w2_clean_bce` shows R2 alone is insufficient — with a clean BCE pen head it collapses to 57.31% CER and `lift_raw=0.0054`. The win is R2 **coupled with** the flow-matched pen head; report it that way.
- **MDN-RNN.** 93.65% CER / 6.7% Top-1 is a non-converged 2.86M-param run (6.5× fewer params). It shows MDN trains slower at this budget, not an asymptotic gap. Do not cite "R2 beats MDN by 70 pts."
- **vs raster diffusion.** The ledger contains no DiffusionPen / One-DM / Emuru numbers under this protocol; the comparison is structural only: 18.8M params, 0 s adaptation (ICL) or ~4.8 s/writer (LoRA-8), ~840 cps, native stroke kinematics (slant, lifts, order — measurable and editable). Raster models emit pixels at UNet-scale cost and cannot be scored on EER/slant/lift. Claim "a far smaller, kinematics-preserving few-shot alternative," not "most sample-efficient," until a matched-K head-to-head exists.

## 2. Methodological & Statistical Audit

**Leakage.** Clean: frozen writer-disjoint split (`7ecf490c…`, 135/15/20), `decode_guardrails=false` throughout; one checkpoint (`champ_v2_static` EMA) and one sampler (`Euler 40 NFE`, `cfg=(2.0,2.5)`, `style_cfg_interval=null`) selected on Val by a stated rule and evaluated once on Test. Two disclosure gaps: (i) the rule "lowest CER among Top-1 ≥ 45%" is compound — the pre-registration record must show it predates the Val CFG sweep; (ii) LoRA-8 (rank 8 / 200 steps / 1/K prior) differs from Wave-1's rank-4 / 100-step recipe and the ledger does not say where it was tuned.

**Val→Test transfer.** Val 14.55% [11.2, 18.3] → Test ICL 13.11% [10.2, 16.9] / LoRA-8 14.20% [11.5, 17.7]. Both land inside the Val CI; no Val-overfitting signature. Top-1 falls 48.9% → 39.0% (ICL), but the task went 15-way → 20-way and the Oracle itself fell 90.33% → 84.13%, so Test is simply a harder writer set; LoRA-8 (47.8%) recovers Val level. Statistical honesty: with n=20 writers, Top-1 CIs span ~±14 pts; ICL vs LoRA-8 **CER** differences at every K sit inside heavily overlapping CIs and must not be called significant. The one near-disjoint contrast is K=25 Top-1 (59.5% [48.0, 70.2] vs 38.5% [26.0, 52.0]). Both arms score the same writers — report a **paired** writer-level bootstrap of the difference; it is the correct test and will be tighter.

**(a) ICL/LoRA crossover.** At K=1 ICL wins CER (18.86% vs 21.79%) at equal Top-1 (38.8/39.0%): 200 steps on one exemplar overfits weights, and the frozen prior via attention is the better regularizer. From K=3 ICL is flat — 13.1–13.2% CER, 37.8–40.5% Top-1, Cos +0.354→+0.378 — the signature of hard truncation at the 384-token prefix. LoRA-8 keeps absorbing style: Top-1 49.5→47.8→53.8→59.5% ("monotonic within noise" — note the K=5 dip), Top-5 91.0%, EER 18.25→14.63%, Cos +0.442, slant 3.63° at K=25, for ~4.8 s/writer and ~12% throughput loss (842→742 cps). Operational rule: ICL for K≤3 or latency-critical; LoRA-8 for K≥5 when identity fidelity matters.

**(b) Unseen-CER artifact.** `unseen_chars` is the complement of the K-shot support. At K=1 nearly everything is unseen (ratio 0.99 — uninformative). By K=25 common letters have migrated to `seen_chars`, leaving rare punctuation/capitals, so Unseen CER rises 17.5%→24.0% while Overall stays 13.2% and Seen rises only 11.69%→12.69%. Denominator-composition bias, not degradation. Fix: report CER on a **fixed** held-out character set across K, or stratify by character class.

**(c) Ingestion domain gap.** GoodNotes filled-polygon PDFs recover 49–63 lifts vs 20–25 native (2–3× over-segmentation); photos give 1-px integer skeletons with staircasing. LoRA, which rewrites weights, faithfully learns the corrupted kinematics; ICL extracts style through attention while the frozen prior preserves native dynamics, and σ=2.0 Gaussian smoothing suffices for photos. Important and practically decisive — but currently **qualitative** (no CER/EER in the ledger). Label it so, or quantify.

## 3. Limitations & Failure Modes

1. **Gap to ceiling:** ~7.7 pt CER (13.11 vs 5.46), ~24.6 pt Top-1 (59.5 vs 84.1), EER 14.63% vs 8.36%, Cos +0.442 vs +0.590.
2. **135 training writers.** 2k-writer synth lifted Top-1 (`w5` 47.6% vs `w1` 31.6%) but not CER (21.87 vs 21.74%): writer diversity, not stroke volume, is binding.
3. **MDN-RNN non-converged** at 8k steps — budget-matched, not convergence-matched.
4. **Sampler fragility.** Same weights: Heun + `style_cfg_interval=[0.2,0.8]` yields 22–29% CER; Euler/null yields 14.55%. Many CFG points were scored on Val — a multiple-comparison risk only partially mitigated by the single Test run.
5. **Single seed per config;** no seed variance reported anywhere.
6. **`intra_writer_diversity_ratio`** explodes as its denominator → 0; report a clipped or additively-smoothed form.
7. **Repeated characters** (`TTT UUU VVV WWW`) fail — consistent with attention collapse on identical tokens.
8. **Unidentified CER bottleneck:** oracle-duration was *worse* (25.74% vs 22.25%), ruling out duration but naming nothing.
9. **Prefix-LM masking reliably hurts** (`champ_v2_prefix` 27.65% CER / 20.0% Top-1).

## 4. Phase 3 Roadmap (ranked by ROI)

1. **InkSight-Derenderings, 5k+ real writers.** ~37× writer count attacks limitation 2 — the only lever that has moved Top-1 by double digits — with real rather than synthetic style variance, so CER should move too. Target >75% Top-1 via LoRA-8 at K=25; pair with a ≥1k-token ICL prefix so ICL stops saturating at K=3.
2. **`DerenderingNoiseAugmentor` in cached training.** Inject 2–3× lift over-segmentation, 1-px quantization and smoothing into a fraction of training strokes so LoRA on ingested PDF/photo strokes stops inheriting corruption; add a lift-merge heuristic at ingestion. Ship a **quantified** PDF/Photo test set.
3. **Multilingual Unicode, Arabic first.** Codepoint embeddings with script/direction tokens; Arabic's contextual ligatures and diacritics are the hardest stress test of chord-frame R2. Bundle the repeated-character fix (character-index positional features) and per-script CER.

Also required before submission: paired bootstraps, fixed-set Unseen CER, 3 seeds on the champion, and a converged MDN baseline. With these, the paper is publishable as "small, fast, kinematics-preserving few-shot stroke generation with an honest ~8-pt CER gap" — not as a SOTA claim.
