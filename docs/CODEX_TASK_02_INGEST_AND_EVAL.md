# Codex Engineering Task 02: PDF/Photo Ingestion Front-End, Dual Renderers, Online CTC HTR/Aligner & Writer-ID Eval Suite

Read `docs/RESEARCH_BRIEF.md`, `docs/FABLE_SPEC_V1.md`, and the existing `src/handwriting/` package before editing.
Use `.venv/bin/python` and `.venv/bin/pytest`.

## Deliverables

### 1. Real-World Ingestion Front-End (`src/handwriting/ingest/`)
- `appearance.py`:
  - Dataclass `AppearanceProfile(nib_width_rel: float, pressure_gain: float, ink_rgb: tuple[int,int,int], bg_rgb: tuple[int,int,int])` cleanly decoupled from stroke geometry.
- `pdf_extract.py`:
  - Uses PyMuPDF (`fitz`) to extract stylus handwriting from PDFs (`extract_pdf_strokes(pdf_path, page_indices=None)`).
  - Handles **both** stylus export manifolds (Fable Spec §4):
    1. **Open stroked vector paths** (Apple Notes / reMarkable / standard vector PDFs): directly samples cubic Bézier (`c`), quad (`qu`), and line (`l`) segments into polylines; captures stroke width.
    2. **Closed filled pressure-brush polygons** (GoodNotes / Notability style offset ribbons): detects closed filled shapes with elongated ribbon geometry, recovers exact centerlines AND half-width `w_t` via **opposite-vertex midpoint pairing** (splitting boundary at the two extreme endpoints along the major axis / max geodesic distance and pairing the two sides by arc-length), with raster-skeleton fallback if pairing fails or shape is self-intersecting.
  - Segments extracted strokes into horizontal text lines (y-interval clustering, top-to-bottom, left-to-right within each line) and canonicalizes each line into `CanonicalStrokeSample` + `AppearanceProfile`.
  - Includes a test fixture builder `create_synthetic_stylus_pdf(sample, out_path, mode="stroked"|"filled_polygon")` that writes genuine PDF vector/polygon files via `fitz` for end-to-end testing!
- `photo_derender.py`:
  - `SkeletonTrajectoryDerenderer`: offline-to-online converter for paper/stylus photos & raster PDFs using adaptive binarization + ink/bg color & stroke width estimation + morphological thinning (`scipy` / Zhang-Suen in numpy/scipy) + junction-aware smooth-tangent stroke tracing + line segmentation -> `(list[CanonicalStrokeSample], AppearanceProfile)`.
  - Clean optional adapter interface `InkSightDerenderer` (raises clear install/download hint if optional TF/InkSight checkpoint is not present, never breaks core imports).
- `canonicalizer.py`:
  - Unified `ingest_reference(path, transcript=None, prefer_inksight=False)` dispatching `.pdf` (vector first, automatic raster fallback if a page has no vector drawings) vs image files (`.png`, `.jpg`, `.jpeg`, `.webp`).

### 2. Dual Renderers & Visual Audit Grids (`src/handwriting/eval/renderer.py`)
- `render_neutral(points, height=64, line_width=1.5, pad=8) -> np.ndarray`: fixed deterministic black-on-white anti-aliased raster renderer (zero texture, fixed width) used as the **primary renderer-invariant legibility & HWD canvas** (Fable Risk #1).
- `render_appearance(points, appearance: AppearanceProfile, height=96, pad=12) -> np.ndarray`: parametric physical pen renderer with velocity/curvature-modulated width tapering, ink color, and optional paper tint.
- `export_svg(points, out_path, appearance=None)`: crisp vector SVG export via `svgwrite`.
- `save_audit_grid(rows, out_path)`: renders high-DPI PNG comparison sheets where each row displays `Real Reference | Generated (Neutral) | Generated (Appearance) | Real Held-Out GT` with text labels and per-row metrics (writer ID, K, CER, style cos sim).

### 3. Online CTC HTR + Forced Aligner (`src/handwriting/eval/online_htr.py`)
- Script-agnostic `CharVocab` (Unicode codepoints from dataset + `<blank>` = 0 + `<unk>`).
- Compact `OnlineCTCHTR` (~1.2M–2M params): 3-layer 1D Conv (total stride 2 or 4, careful with short words!) + 2-layer BiGRU + linear CTC logits over R1 `[dx, dy, lift]`.
- `decode_greedy(log_probs)` -> predicted strings + exact Levenshtein `compute_cer(pred, ref)` and `compute_seen_unseen_cer(pred, ref, seen_chars)` (aligning pred vs ref via edit-distance backtrace so errors on characters in `seen_chars` vs `unseen_chars` are accounted cleanly!).
- **CTC Forced Aligner (`forced_align(log_probs, target_ids)`)**: Viterbi monotonic alignment mapping unsegmented strokes + known transcript to per-character spans `(start_t, end_t)` in <50ms (needed for real PDF/photo inference!).
- Runs cleanly on Apple MPS (`torch.backends.mps.is_available()`) and CPU. Note: `nn.CTCLoss` on PyTorch MPS can fall back or error on some versions — explicitly run `F.ctc_loss` on CPU float32 (fast for batch 64!) while keeping the backbone on MPS/CPU!

### 4. Online Writer-ID / Style Embedding Evaluator (`src/handwriting/eval/writer_id.py`)
- Compact `OnlineWriterEncoder` (~1.5M params): multi-scale 1D Conv + attentive mean/std pooling -> L2-normalized 128-d writer embedding + cosine-margin classifier head (train writers ONLY) + auxiliary geometric moment regression head (slant, aspect, lift ratio).
- Evaluates unseen test writers via:
  - `writer_cosine_sim(gen_emb, ref_emb)`
  - `writer_top1_top5(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids)`
  - `writer_verification_eer(gen_embs, true_writer_ids, gallery_embs, gallery_writer_ids)`

### 5. Unified Evaluation Harness & Training Script (`src/handwriting/eval/suite.py` & `scripts/train_eval_models.py`)
- `suite.py`: computes the full Fable metric vector (`cer_overall`, `cer_seen`, `cer_unseen`, `unseen_to_seen_cer_ratio`, `writer_cos_sim`, `writer_top1`, `writer_top5`, `moment_err_slant`, `moment_err_aspect`, `moment_err_lift_ratio`, `moment_err_baseline`, `intra_writer_diversity_ratio`) and `append_ledger_row(...)` writing structured JSONL rows to `experiments/ledger.jsonl`.
- `scripts/train_eval_models.py`: CLI script that trains both `OnlineCTCHTR` and `OnlineWriterEncoder` on the frozen BRUSH train split (`data/processed/brush/`), evaluates on frozen val/test splits, and saves checkpoints + validation metrics to `checkpoints/eval/`.

### 6. Unit Tests (`tests/`)
- `tests/test_ingest.py`: round-trip tests on real generated PDFs (both stroked vector AND filled pressure-brush polygon modes -> centerline recovery Chamfer < 0.04 x-height & width recovery!) + synthetic paper photo derendering test!
- `tests/test_eval_suite.py`: tests neutral & appearance renderers, SVG export, audit grid PNG output, OnlineCTCHTR forward/backward + greedy decode + seen/unseen CER + Viterbi forced alignment, OnlineWriterEncoder forward/EER/Top-1, and ledger JSONL appending.

## Acceptance Gate
- All existing 48 tests + all new tests pass cleanly under `.venv/bin/pytest -q` (0 failures, 0 NaNs).
- Ruff format & lint clean (`ruff check src tests scripts`).
- Print summary of all modules, PDF polygon centerline Chamfer error, and test results.
