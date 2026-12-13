# Codex Engineering Task 01: Core Repo Scaffold, Data Pipeline & Stroke Representations

Read `docs/RESEARCH_BRIEF.md` and `docs/FABLE_SPEC_V1.md` before writing code.
Use the local virtualenv Python at `.venv/bin/python` for running tests.

## Deliverables

1. **Package & Config Setup**
   - `pyproject.toml`: Python package `handwriting` (`src/` layout), dependencies: `torch`, `numpy`, `scipy`, `einops`, `scikit-learn`, `pymupdf`, `pillow`, `matplotlib`, `pyyaml`, `svgwrite`, `pytest`.
   - `.gitignore`: ignore `data/raw/`, `data/processed/`, `checkpoints/`, `outputs/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`.
   - `experiments/ledger.jsonl` (empty starter file) and `experiments/README.md` documenting the immutable experiment schema (`exp_id`, `git_commit`, `timestamp`, `config_path`, `split_hash`, `metrics`, `audit_grid_path`).

2. **Canonical Stroke Schema (`src/handwriting/schema.py`)**
   - Dataclass `CanonicalStrokeSample`:
     - `writer_id: str`
     - `sample_id: str`
     - `text: str` (Unicode, script-agnostic)
     - `points: np.ndarray` shape `(N, 4)` float32: columns `[x, y, width, lift]`
       - Coordinate convention: **x-right, y-up, baseline at y = 0, x-height = 1.0**, origin shifted so first ink point starts at `x = 0`.
       - `width`: normalized nib width (`0.0` if unavailable; always decoupled from geometry).
       - `lift`: `1.0` at the final point of each continuous pen-down stroke (pen lifts *after* this point), `0.0` otherwise.
     - `char_ids: Optional[np.ndarray]` shape `(N,)` int32 mapping each point to character index in `text` (`-1` if unaligned/transition).
     - `timestamps: Optional[np.ndarray]` shape `(N,)` float32 (seconds, optional).
     - `source: str` (e.g. `"brush"`, `"pdf_vector"`, `"pdf_polygon"`, `"photo_derendered"`, `"synthetic"`).
     - `meta: dict` (raw stats such as estimated `baseline_y`, `x_height`, `raw_scale`, `nib_width_px`).
   - Script-agnostic normalization function `canonicalize_points(xy, lifts, widths=None, y_down=True)`:
     - Converts `y_down` (screen/image coordinates) to `y_up`.
     - Estimates baseline and x-height robustly from stroke vertical density / percentiles (no Latin-only heuristics), normalizing so `x_height = 1.0`, `baseline = 0.0`, `x[0] = 0.0`.
     - Handles degenerate short/single-stroke samples safely without NaN/div-by-zero.

3. **Data Loaders, Splits & Synthetic Pretraining (`src/handwriting/data/`)**
   - `brush.py`:
     - Loads raw BRUSH dataset directory (`BRUSH/{writer_id}/{drawing_id}`), skipping `*_resample20`/`*_resample25` by default.
     - Unpickles `[sentence, drawing, label]` where `drawing` is `(N, 3)` `[x, y, eos]` (10ms sampling) and `label` is `(N, M)` one-hot character assignment.
     - Converts into `CanonicalStrokeSample` with exact `char_ids = label.argmax(axis=1)` (and `-1` if a row is all zeros) and `timestamps = np.arange(N) * 0.01`.
     - Includes `save_processed_dataset()` / `load_processed_dataset()` using efficient `.npz` + JSON index for fast loading on M4 Pro.
   - `splits.py`:
     - `build_frozen_splits(samples, train_frac=0.794, val_frac=0.088, seed=42)` producing strict **writer-disjoint** train/val/test splits (for 170 writers: 135 train / 15 val / 20 test).
     - `build_kshot_eval_manifest(samples, test_writer_ids, ks=(1, 3, 5, 10, 25), seed=42)`: for each writer and each `K`, selects `K` reference samples and disjoint held-out target samples, explicitly recording for every target sample:
       - `seen_chars`: set of characters appearing in the writer's `K` reference samples
       - `unseen_chars`: target characters NOT in `seen_chars`
     - Computes and stores deterministic SHA-256 `split_hash` over writer IDs and manifest pairs.
   - `synthetic.py`:
     - Script-agnostic single-stroke glyph skeleton registry populated with clean parametric Latin lowercase/uppercase/digits/punctuation skeletons including **multiple allograph variants** (2–3 distinct motor forms for key letters like `a, e, g, r, s, t, y, 7`).
     - `SyntheticWriterGenerator`: samples a persistent writer profile `theta = (slant_deg, x_height_ratio, aspect, curvature_gain, join_mode, allograph_map, gp_warp_seed, spacing)` and synthesizes arbitrary word/phrase `CanonicalStrokeSample`s with exact `char_ids`, smooth per-character Gaussian-process warp, cursive connectors when `join_mode` active, and small per-instance motor jitter.
   - `augment.py`:
     - `PairConsistentAugmentor`: applies writer-consistent affine transforms (slant shear, global aspect scale, ±10% arc-length scale) identically across `(ref_samples, target_sample)` pairs — NEVER per word.
     - `CharacterDropoutCurriculum`: randomly drops reference words/characters so a controlled fraction of target characters are guaranteed unseen in the prompt.
     - `DerenderingNoiseAugmentor`: simulates photo-derendering noise (`p=0.3`: point jitter, random stroke direction reversals, merged adjacent strokes, missed pen-lifts) on reference strokes only.

4. **Stroke Representations (`src/handwriting/repr/`)**
   - `r1_arclength.py`:
     - Uniform arc-length resampling (`step = 0.05` x-height default) per continuous pen-down stroke, outputting `(T, 3)` `[dx, dy, lift]` + `char_ids` resampled by nearest arc-length parameter.
     - Exact decoder `decode_r1(seq)` -> `(T, 3)` `[x, y, lift]`.
     - Flow-matching pen-lift dequantizer (`2*p - 1 + U(-delta, delta)`, `delta=0.3`) and threshold inverter (`p_cont > 0`).
   - `r2_bezier.py`:
     - Canonical $G^1$-continuous cubic Bézier encoder (per Fable Spec §2): splits each pen-down stroke at high-curvature corners and recursively splits segments exceeding max chord error `eps = 0.02` x-height, fitting $G^1$-constrained cubic Béziers parameterized by 6D tokens `[dx3, dy3, alpha, beta, theta_out, move_flag]` (where pen-lift jump tokens have `alpha=0, beta=0, move_flag=1`).
     - Exact decoder `decode_r2(tokens, samples_per_seg=8)` -> dense `(T, 3)` `[x, y, lift]` polyline.
   - `metrics.py`:
     - Render-space geometric reconstruction metrics (bidirectional Chamfer distance on arc-length-resampled polylines + neutral raster IoU/L1) + geometric moment extractor (mean slant angle, aspect ratio, pen-lift ratio, mean stroke length, baseline slope) for both evaluation and Fable's factorized global style head!

5. **Unit Tests (`tests/`)**
   - `tests/test_schema_and_splits.py`
   - `tests/test_synthetic_and_augment.py`
   - `tests/test_representations.py`
   - Every test must pass cleanly under `.venv/bin/pytest -q`.

## Acceptance Gate
- Install package editable (`.venv/bin/pip install --no-deps --no-build-isolation -e .` or verify `PYTHONPATH=src`) and run `.venv/bin/pytest -q`.
- All tests MUST pass with 0 failures and 0 NaNs.
- Print a concise summary of created files, R1 vs R2 compression ratio & Chamfer reconstruction error on synthetic test sentences, and test results.
