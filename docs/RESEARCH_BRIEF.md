# Project Brief: Sample-Efficient Stroke-Based Handwriting Style Learning

## 1. Objective
Develop a **very sample-efficient** generative model that learns an unseen writer's handwriting style from a **very small real sample** (target: 1–25 words / 1–3 lines) and converts arbitrary text into natural, realistic handwriting in that writer's style.

## 2. Confirmed Constraints & Scope
- **Inference Input Modality (Critical):**
  1. **PDF with stylus writing** (e.g., GoodNotes, Notability, Apple Notes, iPad Markup, reMarkable) — extract **embedded vector stroke paths directly** (exact Bézier/polyline geometry + stroke widths) when present, falling back to raster derendering if flattened.
  2. **Photo / scan / screenshot of handwriting on paper or stylus** — offline-to-online stroke derendering (e.g., InkSight / skeleton+ordering trajectory recovery) plus visual appearance estimation (pen thickness, ink color/contrast, texture).
- **Script Scope:** English / Latin (print + cursive) for Phases 0–2, with **strictly script-agnostic architecture & tokenization** (Unicode codepoints/graphemes, no Latin-only heuristics) so Arabic and other scripts can plug in directly later.
- **Compute Budget (Rapid Prototyping):** Local **Apple M4 Pro, 24 GB unified memory, PyTorch 2.11.0 with MPS** (targeting compact 5M–30M parameter models with fast <15–45 min training loops for rapid hypothesis iteration).
- **Core Scientific Challenge:** **Extreme sample efficiency**, especially the **Unseen Allograph Problem** — generalizing accurately to letters that *never appeared* in the user's 3–15 word reference sample while copying observed letters faithfully with realistic intra-writer variation and smooth cursive joins.

## 3. Proposed Architecture & Experiment Tracks

### Ingestion & Rendering Layer (Decoupling Geometry from Ink Appearance)
- **PDF Vector Extractor:** Parse PDF vector paths via PyMuPDF (`fitz`) / `pypdf`, reconstruct pen-up/pen-down strokes, line segmentation, and stroke width/nib profile.
- **Photo/Raster Derenderer:** Line segmentation + offline-to-online trajectory recovery (InkSight or lightweight fallback during offline tests) + estimated nib/ink appearance parameters.
- **Differentiable / Parametric Physical Pen Renderer:** Converts generated stroke trajectories back to crisp SVG AND realistic ink-on-paper raster images matching the user's pen thickness, velocity-pressure tapering, and ink tone.

### Representation Shootout (Phase 1)
Compare three compact stroke representations (all normalized for translation/scale, script-agnostic):
- **R1 (Arc-Length Resampled Deltas):** Uniform arc-length resampling $(\Delta x, \Delta y, p_{\text{down}}, p_{\text{up}}, p_{\text{eos}})$, optional curvature/velocity channels.
- **R2 (Cubic Bézier / Spline Primitives):** Adaptive Douglas-Peucker + cubic Bézier fitting — each token is a continuous geometric curve segment $(dx_1, dy_1, dx_2, dy_2, dx_3, dy_3, p_{\text{lift}})$ (~5–10× shorter sequences than R1!).
- **R3 (Disentangled Latent Stroke Space — InkVAE / FSQ):** Compact sequential VAE or FSQ tokenizer regularized with auxiliary **CTC OCR loss** (legibility) + **Writer-ID / contrastive style loss** (DiffInk-inspired).

### Generative Model Tracks (Phase 2)
- **Track 0 (Baseline):** Compact Transformer/RNN-MDN with decoupled Writer + Character Style Descriptors (DSD-inspired) on BRUSH.
- **Track 1 (Primary Bet — StrokeFlow-IC):** **Flow-Matching Span-Infilling DiT** (inspired by F5-TTS/Voicebox + DiffInk + InkSpire + BoundInk).
  - Input sequence concatenates `[ref_strokes | noisy_target_strokes]` conditioned on `[ref_text | target_text]` with explicit character-boundary / duration alignment.
  - Self-attention simultaneously copies observed character allographs from the prompt and infers unobserved allographs through the learned cross-writer motor prior.
  - 4–12 ODE steps (Rectified Flow / Euler or midpoint) for fast inference.
- **Track 2 (Autoregressive Alternative — StrokeGPT-FSQ):** Causal Transformer over discrete FSQ stroke/Bézier tokens with native in-context prompting `<ref_text><ref_tokens><target_text> -> <target_tokens>` (zero duration predictor required).
- **Track 3 (Adaptation Curve):** Measure 0-step In-Context prompting vs. prior-regularized few-shot Test-Time Adaptation (Style-Prefix / Rank-4 LoRA, 20–100 steps) across $K \in \{1, 3, 5, 10, 25\}$ reference words.

### Training Data Strategy (Solving Online Writer Scarcity)
1. **BRUSH** (170 writers, 27,649 char-labeled stylus words — immediate open download) for Phase 0–2 prototyping with strict writer-disjoint splits (135 train / 15 val / 20 test).
2. **Synthetic Kinematic Pretraining** (Hershey/single-line stroke fonts + writer-consistent global slant/aspect/curvature + per-character parametric allograph perturbations + cursive connectors -> 5,000+ synthetic writers) to test pretraining lift on unseen-character generalization.
3. **DeepWriting / IAM-OnDB** (full lines) + **InkSight-Derenderings** (HuggingFace) for Phase 3 scaling.

## 4. Automated Evaluation Protocol
All models evaluated on the **exact same frozen writer-disjoint split** across $K \in \{1, 3, 5, 10, 25\}$ words:
1. **Legibility:** Frozen HTR (TrOCR / PARSeq) -> **CER / WER** (overall, plus **Seen-Char vs. Unseen-Char**).
2. **Style Fidelity:** Rendered **HWD** (`aimagelab/HWD`), frozen **Writer-ID Cosine Similarity & Top-1/Top-5**, plus **Kinematic/Geometric Moment Error** (slant, x-height ratio, aspect ratio, pen-lift/cursiveness ratio, curvature/jerk).
3. **Human Naturalness / Anti-Font Collapse:** Intra-writer variation across repeated instances of the same word/letter compared to real human variance.
4. **Visual Audit Grids:** Automated side-by-side PNG sheets (`Real Ref | Generated | Real Held-Out GT`).
