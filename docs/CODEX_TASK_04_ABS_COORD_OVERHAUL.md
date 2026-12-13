# Codex Engineering Task 04: Fable Audit v2 — De-Trended Absolute Coordinates, Chord-Frame R2, Dual CFG, Fast Precomputed Cache & Gate-0 Overfit Harness

Read `docs/FABLE_AUDIT_V2.md` thoroughly before making any edits. Every mathematical choice below directly implements Fable's Audit v2 specification. Do NOT touch `checkpoints/eval/` or `data/processed/brush/splits.json`.

## Deliverables

### 1. De-Trended Absolute Coordinate & Chord-Frame Representations (`src/handwriting/repr/abs_coords.py`)
Keep existing `r1_arclength.py` (`encode_r1`, `decode_r1`) and `r2_bezier.py` (`encode_r2`, `decode_r2`) 100% backward-compatible so `OnlineCTCHTR`, `OnlineWriterEncoder`, `MDNBaseline`, and all existing tests keep working!
Add a clean new module `src/handwriting/repr/abs_coords.py` implementing Fable Audit v2 §2:

- **Train-set normalization stats dataclass `ChannelStats`**:
  - `representation`: `"r1_abs"` or `"r2_abs"`
  - `w_bar`: float (empirical mean phrase width / char count from BRUSH train split, e.g., `~0.9–1.2` x-heights/char)
  - `mean`: `np.ndarray` shape `(D_geom,)` float32 (2 for `r1_abs`, 6 for `r2_abs`)
  - `std`: `np.ndarray` shape `(D_geom,)` float32 (strictly > 1e-4)
  - `save(path)` / `load(path)` JSON serialization + `assert_normalized(z_geom, valid_mask)` asserting `|mean| < 0.08` and `|std - 1| < 0.15` on large train batches!

- **R1 De-Trended Absolute (`r1_abs`, 3D token `[x_tilde, y_tilde, lift]`)**:
  - Resample polyline via `encode_r1(sample, step=step)` (support configurable `step=0.05` or `step=0.10`), integrate exact `(x, y)` coordinates of each resampled point.
  - Given `num_chars = max(1, len(sample.text))` and `N = len(pts)`:
    - Linear ramp `ramp[i] = (i / max(1, N - 1)) * num_chars * w_bar`
    - Raw geometry: `[x - ramp, y]` (2D) + `lift` in `{0.0, 1.0}`
    - Standardized geometry: `(raw - mean) / std`
  - Exact decoder `decode_r1_abs(seq_norm, num_chars, stats) -> (N, 3) [x, y, lift]` (NO cumulative sum! Adds `ramp` back directly, thresholds `lift > 0.5`, sets `lift[-1] = 1.0`).

- **R2 De-Trended Absolute + Chord-Frame Shape (`r2_abs`, 7D token `[x3_tilde, y3_tilde, c1u, c1v, c2u, c2v, move]`)**:
  - Encode via `encode_r2_with_chars(sample, eps=0.02, corner_angle=50)` -> get segment endpoints `p0, p3`, cubic handles `h1, h2`, `move` flag, and `char_ids`.
  - For each token `i` (with endpoint `p3 = (x3, y3)`):
    - De-trended endpoint: `x3_res = x3 - (i / max(1, N - 1)) * num_chars * w_bar`, `y3_res = y3`.
    - For **draw** tokens (`move == 0`): let chord `d = p3 - p0`, `L = max(norm(d), 1e-4)`, unit chord frame `u = d / L`, `v = [-u_y, u_x]`. Compute scale- & rotation-invariant chord-frame handle coords:
      - `c1 = [dot(h1 - p0, u), dot(h1 - p0, v)] / L`
      - `c2 = [dot(h2 - p3, u), dot(h2 - p3, v)] / L`
      - Clamp `(c1, c2)` cleanly to `[-2.5, 2.5]` for extreme degenerate chords so tails stay strictly bounded!
    - For **move** tokens (`move == 1`): set `c1 = (0, 0)`, `c2 = (0, 0)` (these 4 shape channels MUST be masked out of flow MSE loss on move tokens!).
  - Exact decoder `decode_r2_abs(seq_norm, num_chars, stats, samples_per_seg=8) -> (T_pts, 3) [x, y, lift]`:
    - Un-standardize all 6 geometry channels, add `ramp` back to `x3`, threshold `move = (seq_norm[:, 6] > 0.5)`, force `move[0] = True`.
    - For each draw segment `i` from `p0 = p3[i-1]` to `p3 = p3[i]`: reconstruct `d = p3 - p0`, `L = norm(d)`, frame `(u, v)`, `h1 = p0 + L*(c1u*u + c1v*v)`, `h2 = p3 + L*(c2u*u + c2v*v)`, evaluate exact cubic Bézier with `samples_per_seg` points! (If `L < 1e-6`, emit `p3` directly.)
    - Verify round-trip Chamfer error on real/synthetic strokes is `< 0.006` x-height (identical precision to `r2_bezier`, with ZERO cumulative sum!).

### 2. Multiprocessing Precomputed Cache Builder (`scripts/precompute_cache.py` & `src/handwriting/data/cache.py`)
- Precomputes and saves compact float16/float32 `.npz` + `stats.json` caches for BOTH `r2_abs` (target cap 256, `eps=0.02`) and `r1_abs` (step `0.10` for fast sanity/shootout, plus optional `--step 0.05`) using `multiprocessing.Pool` across CPU cores!
- Stores per sample: raw un-normalized `(N, 2)` or `(N, 6)` geometry, `pen/move (N,)`, `char_ids (N,)`, `text`, `writer_id`, `sample_id`, `moments (4,)`, plus exact train-set `ChannelStats` computed strictly on `splits["train"]` writers only (zero val/test leakage!).
- Provides `CachedStrokeDataset` loader supporting fast O(1) lookup (`< 0.1 ms` per batch!) AND **fast closed-form pair-consistent affine augmentation directly in cached coordinate space** (applying shared shear `x' = x + tan(slant)*y`, scale `sx, sy` to endpoints + recomputing `c1, c2` or scaling handles in vectorized NumPy without re-running Bézier fitting!!).

### 3. Upgraded `StrokeFlowIC` DiT (`src/handwriting/model/dit.py` & `conditioning.py`)
Update `StrokeFlowIC` (keeping backward compatibility with existing tests for `r1`/`r2` while supporting `r1_abs` and `r2_abs` cleanly!):
- **De-trended standardized representation (`r1_abs` / `r2_abs`)** using attached `ChannelStats` buffer (`stats_mean`, `stats_std`, `w_bar`).
- **Separate clean BCE pen/move head (`pen_mode="factorized"` default for `r1_abs` / `r2_abs`)** excluded from continuous flow channels! (Geometry flow operates cleanly on standardized 2D `[x̃, ỹ]` for `r1_abs` or 6D `[x̃₃, ỹ₃, c₁ᵘ, c₁ᵛ, c₂ᵘ, c₂ᵛ]` for `r2_abs`.)
- **Masked shape-channel loss on `move` tokens for `r2_abs`**: endpoints `[x̃₃, ỹ₃]` are supervised on ALL valid target tokens, while chord-frame handle channels `[c₁ᵘ, c₁ᵛ, c₂ᵘ, c₂ᵛ]` are ONLY supervised where `move == 0` (draw tokens)!
- **Auxiliary local smoothness consistency loss** on clean 1-step estimate $\hat{x}_1 = x_t + (1-t)v_\theta$ (Fable §2):
  `L_smooth = 0.5 * mean(||(p_hat[i+1] - p_hat[i]) - (p_true[i+1] - p_true[i])||^2)` on adjacent pen-down (`move[i+1] == 0` / `lift[i] == 0`) pairs, weighted by `t`! (Replaces the old cumulative-sum `position` loss when using `*_abs`!)
- **Logit-normal timestep sampling**: `t = sigmoid(randn(B))` (configurable `timestep_sampling="logit_normal" | "uniform"`).
- **Segment-reset RoPE + learned 2-way segment embedding** (`seg_embed = nn.Embedding(2, d)`, `0 = ref`, `1 = target`, RoPE positions restart at `0` for the target span!).
- **Independent text & style dropout** (`text_drop_prob=0.10`, `style_drop_prob=0.10`, plus `ref_text_drop_prob=0.30`) enabling **Dual CFG** in `_sample_tokens`:
  `v = v_empty + cfg_text * (v_text - v_empty) + cfg_style * (v_both - v_text)` (with clean fast path when `cfg_text == 1.0 and cfg_style == 1.0`, i.e., `cfg=1.0`!).
- **Per-channel flow loss & data-blind baseline logging**: log `flow_pos`, `flow_shape` (for R2), `flow_blind_ratio` (ratio of model flow MSE to data-blind predictor MSE on the batch, so we ALWAYS know immediately if the model is truly learning signal vs noise!).
- **Support fast cached batches** (`prepare_cached_batch`) so training runs at `<= 0.4 s/step` on M4 Pro MPS (`d=384, depth=6, heads=6`, ~11M DiT, `ref_len=128` random contiguous window from the writer's $K$ reference samples, `target_len<=256` -> total `L <= 384`)!

### 4. Gate-0 Overfit Script & Updated Experiment Runner (`scripts/gate0_overfit.py`, `scripts/run_experiment.py`, `configs/`)
- `scripts/gate0_overfit.py`: Fable's mandatory **Gate 0 (64-sample overfit sanity check)**:
  - Picks 64 fixed real BRUSH samples from train, runs `steps=400` (`batch=32`, `lr=1e-3` cosine), logs `flow_blind_ratio` every 50 steps, evaluates those 64 samples with `nfe=32` midpoint/Euler ODE (`cfg_text=1.0, cfg_style=1.0`), resamples decoded strokes cleanly into `OnlineCTCHTR` R1 format, computes CER & Writer cosine sim, and writes `outputs/gate0_<repr>/audit_grid.png` + `metrics.json`!
  - Pass criteria printed clearly: `flow_blind_ratio < 0.15` and `cer_overall < 0.15`!
- Update `scripts/run_experiment.py` to support precomputed caches (`--cache-dir`), Dual CFG (`cfg_text`, `cfg_style`), `r1_abs` / `r2_abs`, cosine LR schedule with warmup (`warmup_steps=100`), and periodic mid-training audit grid snapshots (`audit_every: 500`)!
- Add clean configs:
  - `configs/exp_002_r2_abs.yaml` (`r2_abs`, `d=384, depth=6, heads=6`, `max_ref_len=128, max_seq_len=384`, `batch_size=48, micro_batch_size=48`, `max_steps=2000`, `lr=5e-4`, `nfe=32`)
  - `configs/exp_002_r1_abs.yaml` (`r1_abs` step=0.10, `d=384, depth=6, heads=6`, `max_ref_len=192, max_seq_len=576`, `batch_size=32, micro_batch_size=16`, `max_steps=2000`, `lr=5e-4`, `nfe=32`)

### 5. Unit Tests (`tests/test_abs_coords_and_cache.py`)
- Round-trip reconstruction tests for BOTH `r1_abs` and `r2_abs` (Chamfer < 0.008 x-height, zero cumulative drift, exact handling of single-point dots & move tokens).
- Normalization assertion test (`|mean| < 0.05`, `|std - 1| < 0.1`) on synthetic multi-writer batches.
- Closed-form cached affine augmentation equivalence test (verify cached affine transform matches raw-point affine transform!).
- `StrokeFlowIC` forward, loss (checking `move`-token shape masking + `flow_blind_ratio` + `smooth` loss + segment-reset RoPE), Dual CFG sampling, and 2-step `gate0_overfit.py` smoke test!

## Acceptance Gate
- All existing 104 tests + all new tests pass under `.venv/bin/pytest -q` (0 failures, 0 NaNs).
- `ruff check src tests scripts` and `ruff format --check src tests scripts` clean.
- Print summary of all new modules, R2 chord-frame round-trip Chamfer error, and test count.
