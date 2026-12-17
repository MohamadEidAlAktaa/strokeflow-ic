# Codex Task 08: Stage 3 Core Modules (AMR, Derender Quality Filter, Char-RAG ICL)

Implement three clean, standalone, strictly deterministic modules following repository conventions (`src/handwriting/`) and Fable's Phase 3 spec (`docs/FABLE_PHASE3_SOTA_PLAN.md`), plus comprehensive unit tests in `tests/test_stage3_core.py`. Do NOT modify `checkpoints/eval/*`, `data/processed/brush/splits.json`, or any existing frozen test expectations.

## 1. `src/handwriting/eval/amr.py` — Appearance-Matched Renderer (AMR)
Implements Fable's physically principled, zero-pixel-copy renderer for evaluating vector trajectories on image-space HWD/TrOCR benchmarks against offline IAM SOTA models.

- `AMRProfile` (frozen dataclass):
  - `nib_width_px: float = 2.4`
  - `velocity_beta: float = 0.3`
  - `ink_mean: float = 45.0`
  - `ink_std: float = 22.0`
  - `bg_mean: float = 248.0`
  - `bg_std: float = 4.0`
  - `edge_psf_sigma: float = 0.7`
  - `ink_rgb: tuple[int, int, int] = (45, 45, 45)`
  - `bg_rgb: tuple[int, int, int] = (248, 248, 248)`
  - `height: int = 64`
- `_otsu_threshold(gray: np.ndarray) -> float`: pure NumPy 256-bin Otsu thresholding on uint8 grayscale.
- `estimate_amr_profile(ref_images, *, target_height: int = 64, velocity_beta: float = 0.3) -> AMRProfile`:
  - Accepts a nonempty sequence of `PIL.Image.Image` or `np.ndarray` (H×W or H×W×3/4).
  - Completely deterministic; extracts ONLY scalar/color summary statistics (no pixel copying).
  - For each image, convert to RGB and grayscale, strip pure-white right/left padding borders conservatively (columns with `min(gray) >= 252` only if at least 4 content columns remain), resize proportionally to `target_height`.
  - Compute Otsu threshold (if image is uniform/low contrast `bg - ink < 15`, skip it; fall back to defaults if none have ink).
  - `ink_mask = gray < thresh`. Reuse `_thin` from `..ingest.photo_derender` (or fallback when empty) and `scipy.ndimage.distance_transform_edt(ink_mask)` to collect `2.0 * edt[skeleton > 0]`. `nib_width_px = float(np.clip(np.median(widths), 1.0, 8.0))`.
  - `ink_mean`, `ink_std` from `gray[ink_mask]` (clamped `ink_mean` in `[0, 210]`, `ink_std` in `[0, 60]`).
  - `bg_mean`, `bg_std` from `gray[~ink_mask]` (excluding 2-px dilated border around ink so anti-aliased fringe doesn't bias bg; clamped `bg_mean` in `[180, 255]`, `bg_std` in `[0, 25]`).
  - `ink_rgb`, `bg_rgb` = rounded median RGB of ink and background pixels (clamped `[0, 255]`).
  - `edge_psf_sigma`: estimate from gradient magnitude along the ink boundary band (`contrast / (sqrt(2*pi) * median_grad)`), clamped to `[0.45, 1.3]`.
- `render_amr(points: np.ndarray, profile: AMRProfile, *, height: int = 64, pad: int = 6, supersample: int = 4, seed: int = 0) -> np.ndarray`:
  - Reuse `_layout` from `.renderer` and `geometry` / `stroke_slices` (handles `(N, 3)` and `(N, 4)` y-up strokes, plus empty input cleanly).
  - Scale `w0 = profile.nib_width_px * (height / profile.height)`.
  - For each stroke path, compute normalized arc-speed `v_hat` in `[0, 1]` from step lengths (dividing by `max(p90_speed, 1e-6)` clipped to `[0, 1]`; `0.5` for length < 2).
  - Velocity modulation: `w(s) = w0 * (1.0 + profile.velocity_beta * (1.0 - v_hat))`, and subtle darkness modulation (faster = slightly lighter, blending up to `12%` toward `bg_mean`).
  - Deterministic per-stroke intensity shift using `np.random.default_rng(seed)` (`±0.4 * profile.ink_std`, scaled onto `ink_rgb` preserving tint, clamped `[0, 240]`).
  - Draw on `supersample`-× float/RGB canvas starting at `bg_rgb` with `ImageDraw` disks + lines (matching `renderer.py`), downsample with `Image.Resampling.LANCZOS`.
  - Apply `scipy.ndimage.gaussian_filter` with `sigma=(profile.edge_psf_sigma, profile.edge_psf_sigma, 0)`.
  - Add deterministic Gaussian paper grain with std `profile.bg_std` (`rng.normal(0, profile.bg_std, arr.shape)`), clamp and return `uint8` RGB `(height, width, 3)`.
- `format_iam_canvas(image, *, height: int = 64, max_width: int = 256) -> Image.Image`:
  - Matches `DiffusionPen`'s `train.py` lines 359–370 exactly: convert to RGB, resize preserving aspect ratio to `height`, if `width <= max_width` white-pad centered to `(max_width, height)` via `ImageOps.pad(..., color="white")`, else shrink proportionally to `width <= max_width` and center-pad on white `(max_width, height)`.

## 2. `src/handwriting/data/derender_filter.py` — 5-Criterion InkSight Quality Gate
- `smooth_savgol_strokes(points: np.ndarray, *, window: int = 5, polyorder: int = 2) -> np.ndarray`:
  - Applies `scipy.signal.savgol_filter` to `x, y` per stroke (`stroke_slices(pen)`), preserving first and last point of every stroke, leaving strokes with `len < window` untouched, and preserving all other columns (pressure, pen-up) and shape/dtype. Supports `(N, 3)` `(x, y, pen)` and `(N, 4)` `(x, y, p, pen)`.
- `check_derender_quality(ref_image, points_px: np.ndarray, text: str, *, trocr_cer: float | None = None, cer_max: float = 0.15, min_coverage: float = 0.85, min_precision: float = 0.85, length_ratio_bounds: tuple[float, float] = (0.8, 1.4), max_strokes_per_char: float = 2.5, radius_px: float = 2.0) -> dict`:
  - `points_px` is `(N, 3)` `(x, y, pen_up)` or `(N, 4)` `(x, y, p, pen_up)` in pixel coordinates matching `ref_image` (`(H, W)` or `(H, W, 3)`).
  - Binarize `ref_image` via `_otsu_threshold` -> `ink_mask`, thin via `_thin` -> `skeleton`.
  - Rasterize `points_px` strokes at 1-px width into `gen_mask` of shape `(H, W)`.
  - Compute:
    - `coverage`: fraction of `skeleton` pixels whose Euclidean distance to `gen_mask` is `<= radius_px` (`0.0` if empty).
    - `precision`: fraction of `gen_mask` pixels whose Euclidean distance to `binary_dilation(ink_mask, iterations=1)` is `<= radius_px` (`0.0` if empty).
    - `stroke_length`: total Euclidean arc length of `points_px` segments (excluding pen-up jumps).
    - `skeleton_length`: pixel-graph arc length of `skeleton` (using `max(1.0, count)` weighted 1 for 4-neighbors, `sqrt(2)` for 8-neighbors, or simply sum of traced edge lengths from `_trace(skeleton)` in `photo_derender.py`!).
    - `length_ratio = stroke_length / max(skeleton_length, 1e-6)`.
    - `num_strokes = len(list(stroke_slices(pen)))`; `strokes_per_char = num_strokes / max(1, len(text.replace(" ", "")))`.
  - Check all enabled gates (if `trocr_cer is not None`, require `trocr_cer < cer_max`). Return dict with `passed`, `coverage`, `precision`, `length_ratio`, `num_strokes`, `strokes_per_char`, `trocr_cer`, `reasons` (list of short failure strings, empty when passed).

## 3. `src/handwriting/model/retrieval.py` — Char-RAG ICL Reference Selector
- `select_char_rag_refs(candidates, target_text: str, *, max_tokens: int = 1024, max_refs: int = 15, style_embeddings: np.ndarray | None = None, text_fn=None, token_len_fn=None) -> list[int]`:
  - `text_fn` defaults to `lambda x: x if isinstance(x, str) else x.text`.
  - `token_len_fn` defaults to `lambda x: len(x.pen) if hasattr(x, "pen") else (len(x.points) if hasattr(x, "points") else max(1, len(text_fn(x)) * 10))`.
  - Build target feature set `F = {unigrams} ∪ {bigrams}` of `target_text` ignoring pure-whitespace unigrams and whitespace-only bigrams.
  - Compute inverse-frequency weight for each feature `f in F`: `w(f) = 1.0 / (1.0 + doc_freq(f))` where `doc_freq(f)` is how many candidates contain `f` (bigrams weighted `1.5×` relative to unigrams so exact character-pair ligatures are prioritized when available).
  - Phase 1 (greedy weighted set-cover): while `len(selected) < max_refs`, pick the unselected candidate `i` with `used_tokens + tok[i] <= max_tokens` that maximizes marginal weight gain (breaking ties deterministically by higher `gain / max(1, tok[i])`, then lower index `i`). Stop Phase 1 when best marginal gain `== 0`.
  - Phase 2 (diversity fill): while `len(selected) < max_refs`, pick the unselected candidate `i` with `used_tokens + tok[i] <= max_tokens` that maximizes minimum cosine distance `1 - cos(e_i, e_j)` to already-selected `j` if `style_embeddings` is provided (L2-normalized internally), or maximizes distinct `(len(text), text[0])` novelty / length spread if `style_embeddings is None`. Break ties by lower index `i`.
  - Edge case: if `candidates` is empty or every candidate exceeds `max_tokens`, return `[]` (or `[argmin(tok)]` only if `allow_overflow` is `True`, default `False`).

## 4. `tests/test_stage3_core.py`
Write clean, fast unit tests covering all three modules and every acceptance criterion above. Run `.venv/bin/pytest -q tests/test_stage3_core.py` and verify 100% pass. Also verify no broken imports across `src/handwriting/`.
