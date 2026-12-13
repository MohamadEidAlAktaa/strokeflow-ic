# Fable Architectural Critique & Phase 0–2 Spec (v1)

# Architectural Critique & Phase 0–2 Specification

## 1. Alignment & Duration in StrokeFlow-IC

**Problem.** F5-TTS infilling assumes a monotonic text↔frame alignment with a known total duration. Handwriting violates both: per-character arc length varies ~10× (`i` vs `m` vs capital `W`), cursive joins have no character owner, and test-time PDF/photo prompts arrive as *unsegmented* strokes with a word/line transcript only.

**Specification.**

- **Decouple the duration predictor from the DiT.** Train a small regressor $g_\phi(c_j, s) \to \hat{\ell}_j$ predicting per-character arc length $\ell_j$ (R1 steps or R2 segments) from character identity $c_j$ and a writer style vector $s$ (pooled from the reference strokes). Target distribution is log-normal; use $\mathcal{L}_{dur} = \|\log \hat{\ell}_j - \log \ell_j\|_1$. Total target length $L = \sum_j \hat{\ell}_j$ fixes the noise span.
- **Soft, not hard, boundaries inside the DiT.** Condition each target position $t$ on a character-posterior $q_t \in \Delta^{|c|}$ produced by a Gaussian expansion of $\hat{\ell}_j$ (centers at cumulative lengths, $\sigma \propto \hat{\ell}_j$), then $e_t = \sum_j q_{tj}\, E(c_j)$. This gives a positional "text-filled" track like F5-TTS without assuming exact segmentation; the DiT learns to shift boundaries. Add a **relative position** channel $\tau_t = t/L$ plus **within-character phase** $\in[0,1]$ so joins live at phase boundaries.
- **Training-time boundaries from BRUSH.** BRUSH has character-level labels — use them to supervise $g_\phi$ and to compute phases. Inject boundary noise ($\pm 15\%$ of $\ell_j$) at training time so the model is robust to the inexact test-time alignment.
- **Test-time prompt alignment (no segmentation).** Run a **CTC-style forced aligner** over the reference: a tiny bidirectional stroke encoder (shared with the Writer-ID head, Q3) trained with CTC on BRUSH; Viterbi decode with the known transcript yields monotone character spans. On the Latin prompt this costs <50 ms. Fallback if CTC confidence < threshold: give the reference *no* per-character text track, only pooled style $s$ — the DiT must be trained with this condition dropped 30% of the time (classifier-free-guidance-style dropout), so both regimes are in-distribution.
- **Masking.** Span-infill masks of 20–100% of the *target word*, never within a stroke in R2 (mask at segment boundaries). Infill at word granularity (ref and target are separate words) matches the K-word setting.

## 2. Representation Pitfalls & Discrete Pen State in Continuous FM

**R1 (arc-length deltas).** Pitfalls: (i) uniform arc-length resampling destroys velocity, so "kinematic" losses (jerk) are undefined — rename to *geometric*; (ii) sequence length ∝ scale, so normalization must be *x-height*-based, not bounding-box; (iii) accumulated integration error in $\sum \Delta$ drifts baseline — add a low-weight absolute-position loss $\|\sum_{t'\le t}\hat\Delta_{t'} - x_t\|$ on the denoised estimate $\hat{x}_1$; (iv) EOS as a separate channel is redundant with known $L$ — drop $p_{eos}$ under FM.

**R2 (cubic Bézier).** Gauge freedom is the primary pitfall: (a) **parameterization gauge** — the same curve admits infinitely many control-point placements (reparameterization $t \mapsto \varphi(t)$); (b) **segmentation gauge** — Douglas–Peucker split points are arbitrary, so $N$ segments ⇄ $N\pm1$ segments represent one stroke; (c) **direction gauge** irrelevant (pen direction is physical). Consequence: the regression target is a *set-valued* map, so MSE/FM averages over the gauge orbit and produces smeared control points. Fixes: **canonicalize** — fit with fixed segmentation rule (split at curvature maxima + fixed max chord error $\epsilon=0.02\,x$-height), and constrain the fit to **$G^1$-continuous** with $P_1 - P_0 = \alpha\,\mathbf{T}_0$, $P_3 - P_2 = \beta\,\mathbf{T}_1$, parameterized by chord-length tangents. Then each token is $(dx_3, dy_3, \alpha, \beta, \theta_{\text{out}})$ — 5 DoF, nearly gauge-free. Expect lower variance but segmentation gauge remains ~30% ambiguous; log reconstruction loss in **render space** (Q4) rather than parameter space.

**R3 (InkVAE/FSQ).** Pitfalls: posterior collapse under strong decoders; FSQ with CTC auxiliary forces legibility but may discard style (under-regularized Writer-ID term). Latents built on 135 writers overfit — the tokenizer *itself* becomes the generalization bottleneck. Keep R3 off the critical path until Phase 3 (needs IAM-OnDB + synthetic).

**Discrete pen bits in Flow Matching.** Three viable options, ranked:
1. **Dequantization**: $p^{\text{cont}} = 2p - 1 + u,\ u \sim \mathcal{U}(-\delta,\delta)$ with $\delta = 0.3$; flow-match jointly; threshold at $0$ after the ODE. Simple; works because pen state is piecewise constant.
2. **Factorized head**: FM on geometry, a separate BCE head on $p$ from the final-step hidden state (predicting the clean target under the FM loss schedule). Avoids the "midpoint 0.5" artifact.
3. **Pen-lift as implicit in R2**: a lifted token has $\alpha=\beta=0$ and a special `move` flag — equivalent to Option 1 but structurally cleaner.
Use Option 1 for R1, Option 3 for R2. In all cases loss-weight the pen channel $\lambda_p = 5$ because lifts are rare (~8% of R1 steps) and a single wrong lift destroys cursiveness metrics.

## 3. Unseen-Allograph Generalization with 135 Writers

Decompose style: $x = f(\text{character content},\ s_{\text{global}},\ s_{\text{local}})$ where $s_{\text{global}}$ (slant, x-height ratio, aspect, pressure/width profile, cursiveness, baseline wobble) transfers *across* characters and $s_{\text{local}}$ (allograph choice: looped vs. open `g`) does not. Unseen-allograph generalization is therefore (a) **exact transfer of $s_{\text{global}}$** and (b) **plausible sampling of $s_{\text{local}}$ from the cross-writer prior conditioned on $s_{\text{global}}$**. Design accordingly:

- **Factorized style encoder**: $s_{\text{global}} \in \mathbb{R}^{32}$ via pooled stroke encoder with an **explicit geometric head** trained to predict the hand-computed moments (slant, aspect, lift ratio) — a strong inductive bias that forces this subspace to be character-independent. Local style is injected per-reference-character via cross-attention (the infilling track) and *cannot* leak to unseen characters except through $s_{\text{global}}$.
- **Character-dropout curriculum**: during training, randomly remove *all* occurrences of a subset of characters from the reference set (so the target contains deliberately unseen letters). This is the exact test condition; without it the DiT learns pure copy.
- **Synthetic kinematic pretraining (design).** Hershey/single-stroke fonts give skeleton allographs $A_c^{(k)}$ (multiple per char: 3–6). Per synthetic writer sample $\theta = (\text{slant } \sigma\sim\mathcal{N}(0,12^\circ),\ \text{x-height ratio}\sim\text{LogN},\ \text{aspect},\ \text{curvature gain},\ \text{join style} \in\{\text{none, partial, full}\},\ \text{allograph choice } k_c)$ — $k_c$ fixed per writer (consistency matters more than realism). Apply writer-consistent affine + per-character smooth random fields (Gaussian-process warp, $\ell = 0.3\,x$-height) + stroke-level jitter for intra-writer variance. 5k writers × 50 words. Expected lift: strong on $s_{\text{global}}$ transfer, weak on realistic ligatures — the key metric is **Unseen-Char CER delta** (EXP-006).
- **Augmentations on BRUSH**: writer-consistent affine on the whole reference+target pair (not per word), random character-dropout, ±10% arc-length rescale. Never per-word augmentation — it corrupts the style signal.

## 4. PDF Vector vs. Photo Derendering — Canonical Normalization

**Domain shift.** GoodNotes/Notability export pressure-sensitive strokes as **filled polygons** (closed outline paths), reMarkable/Apple Notes often as **stroked centerline polylines** with width; InkSight returns ordered centerlines with no width and with ordering/direction errors (~10–20% strokes reversed). These are three different manifolds.

**Canonical stroke form** $\mathcal{S} = \{(x_t, y_t, w_t, \text{lift}_t)\}$ in x-height-normalized, baseline-aligned coordinates:
1. **Polygon → centerline**: detect closed filled paths; compute **medial axis** via Voronoi skeleton of the polygon or by pairing opposite outline vertices (GoodNotes polygons are generated by offsetting a centerline — the two halves are offset copies, so midpoint-pairing recovers the centerline exactly, with $w_t$ = half-distance). Fall back to rasterize-then-skeletonize only if pairing fails.
2. **Ordering & direction canonicalization**: for photo-derived strokes, apply the same CTC aligner (Q1) plus a learned **direction classifier** (stroke-level, trained on BRUSH with random reversals) — Latin handwriting is left-to-right and mostly top-to-bottom, but keep this as a *learned*, not hard-coded, prior for script-agnosticism.
3. **Width decoupling**: strip $w_t$ into the appearance model; the geometry model only sees $(x, y, \text{lift})$. Estimate a nib profile $w = w_0 + w_1\cdot\text{pressure proxy}$ and feed $w_0$ as a scalar to the renderer, never to the DiT.
4. **Baseline/x-height estimation** via robust horizontal-projection or ascender/descender peak fitting; normalize so x-height $=1$. This is script-agnostic if done on stroke density rather than Latin letter heuristics.
5. **Train-time domain randomization**: simulate photo-derendering noise on BRUSH (point jitter, random reversals, merged strokes, missed lifts) at $p=0.3$ so the DiT's reference encoder is robust.

## 5. M4 Pro 24 GB MPS Sizing & Ablation Matrix

**Model.** DiT-small: $d=384$, 8 layers, 6 heads, SwiGLU MLP ×2.67, RoPE on sequence, AdaLN-Zero on $(t, s_{\text{global}})$ ≈ **14M params**. Style encoder: 4-layer, $d=256$ ≈ 3M. Duration net ≈ 0.2M. Total ~17M. MPS caveats: use `bf16` autocast only for matmuls (MPS bf16 is stable on M4; keep norms fp32), avoid `torch.compile` (MPS backend still fragile), no flash-attention — use SDPA memory-efficient path. Sequence: R1 at ~0.05 x-height step ⇒ ~80 pts/char ⇒ cap ref+target at 1024; R2 ⇒ 192. Batch 32 (R1) / 128 (R2). Throughput estimate: R1 ≈ 3–4 it/s, R2 ≈ 12 it/s ⇒ 15 min ≈ 3–10k steps. One epoch of BRUSH train ≈ 850 R1 batches.

**EXP matrix** (all: frozen split, $K=5$ unless stated, metrics CER-seen/unseen, HWD, Writer-ID top-1, lift-ratio error):

| ID | Hypothesis | Variable | Budget |
|---|---|---|---|
| EXP-001 | Pipeline sanity | Track 0 MDN-RNN, R1 | 10 min |
| EXP-002 | Representation | R1 vs R2 (canonical $G^1$), same DiT | 2×25 min |
| EXP-003 | Pen-lift encoding | dequantize vs factorized head | 2×15 min |
| EXP-004 | Alignment | hard boundaries vs soft Gaussian vs none | 3×20 min |
| EXP-005 | Char-dropout curriculum | on/off | 2×20 min |
| EXP-006 | Synthetic pretraining lift | 15 min synth pretrain → 15 min BRUSH finetune vs 30 min BRUSH | 2×30 min |
| EXP-007 | Factorized global-style head | with/without moment supervision | 2×20 min |
| EXP-008 | Adaptation curve | 0-shot ICL vs 50-step LoRA-4, $K\in\{1,3,5,10,25\}$ | 30 min |

Decision gate: proceed to Phase 2 full training only if EXP-002's winner achieves Unseen-Char CER < 1.5× Seen-Char CER on val.

## 6. Three Hidden Risks & Fixes

1. **Evaluation leakage through the HTR and HWD models.** TrOCR/PARSeq are offline models trained on IAM-like data; rendered-stroke legibility depends on the *renderer*, not the geometry, so CER conflates renderer quality with model quality. HWD likewise rewards ink texture matching. **Fix:** evaluate legibility twice — once on a fixed neutral renderer (1-px stroke, no texture) for all models, once with the appearance renderer — and report the neutral number as primary. Add an *online* HTR (train a small CTC model on BRUSH/IAM-OnDB strokes) to score geometry directly.

2. **The "0 words" vs "K words" prompt mismatch is underspecified: K-word references are drawn from the same BRUSH writer's *words*, but real prompts are 1–3 *lines* with a photo/PDF manifold.** The frozen split evaluates in-distribution ingestion; Phase 2 results may not survive real PDFs. **Fix:** before Codex scaffolds, define a **real-prompt smoke set** (10 own-handwriting PDFs + 10 photos with transcripts, writer-disjoint, used only for audit grids) and make the ingestion canonicalizer (Q4) a Phase 0 deliverable with unit tests on GoodNotes/Notability/reMarkable exports — not a Phase 3 afterthought.

3. **Copy-collapse of the infilling objective.** With 135 writers and span-infill, the DiT's lowest-loss solution is to copy reference allographs and ignore $s_{\text{global}}$; unseen letters then revert to the dataset-mean font ("anti-font collapse" metric will catch it late). **Fix:** make character-dropout (Q3) and reference-text dropout mandatory from EXP-002 onward, add an **intra-writer variance loss** — sample two generations per target and penalize $\|\text{Var}_{\text{gen}} - \text{Var}_{\text{real}}\|$ on geometric moments — and gate every experiment on the Seen/Unseen CER ratio, not aggregate CER.

**Scaffolding directive for Codex:** repo modules `ingest/` (canonicalizer + aligner, tested first), `repr/` (R1/R2 with gauge-canonical fit + render-space reconstruction tests), `model/` (DiT, duration, style encoder), `eval/` (neutral renderer + frozen split hash committed), `exp/` (EXP-001…008 configs as YAML, each producing an audit grid and a JSON metrics row).
