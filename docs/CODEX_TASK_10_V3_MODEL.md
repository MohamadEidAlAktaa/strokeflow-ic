# Codex Task 10: StrokeFlow-IC v3 Upgrades (Multi-Corpus, Variable-K, Cached Derender Noise, Velocity-Anchored LoRA)

Implement clean, modular, strictly backwards-compatible Stage 3.2 upgrades to `StrokeFlow-IC` so we can train on combined native stylus (BRUSH) + InkSight-derendered IAM/CVL corpora (both single words AND stitched multi-word lines) without breaking any of the 212 existing tests or frozen checkpoints.

## 1. Cached `DerenderingNoiseAugmentor` & Variable `train_k` (`src/handwriting/data/cache.py` & `scripts/run_experiment.py`)
- In `src/handwriting/data/cache.py`, add `derender_noise(sample: CachedStroke, rng: random.Random, *, jitter_std: float = 0.012, split_prob: float = 0.06, handle_noise: float = 0.02) -> CachedStroke`:
  - Adds small Gaussian jitter to `(x, y)` (`geom[:, :2]`) in physical units, plus `handle_noise` Gaussian jitter to `geom[:, 2:]` on draw tokens (`pen == 0`) when `geom.shape[1] == 6`.
  - With probability `split_prob` on random interior draw tokens (`pen == 0` at index `> 0`), flips `pen[i] = 1` (and zeros `geom[i, 2:]` for R2) to simulate polygon/derendering stroke over-segmentation (never splitting the very last token incorrectly).
  - Returns a new `CachedStroke` without mutating `sample`.
- In `scripts/run_experiment.py` (`CachedPairs` / `_CachedDraws`):
  - Add optional config keys (defaulting to current behavior so all existing configs are 100% unchanged):
    - `train_k_min: int | None = None`, `train_k_max: int | None = None` — when set, each draw picks `k = rng.randint(train_k_min, train_k_max)` (still capped by `len(group) - 1`).
    - `derender_noise_prob: float = 0.0` — when `> 0`, with probability `derender_noise_prob` apply `derender_noise` to each reference stroke (and with probability `0.25 * derender_noise_prob` to the target stroke) using `self.rng`.
    - `extra_cache_dirs: list[str] | None = None` (and optional `corpus_weights: list[float] | None = None`) OR `merged_cache_dir: str | None = None`: allow loading a **combined** cache (or multiple `CachedStrokeDataset`s) cleanly in `run_experiment.py`!
      - Cleanest design: support `extra_cache_dirs` as a list of additional cache directories (each with `strokes.npz` + `stats.json` built with the **same** `w_bar` and `representation`, and optional `splits.json` or writer-ID prefix like `iam_` / `cvl_`). In `CachedPairs`, accept `datasets` (one or more), assign unique global writer IDs (`wid` strings already prefixed `iam_`, `cvl_`), keep writer-uniform sampling across all writers in `train` (optionally scaled by per-corpus weight `corpus_weights`!), and update `model.writer_indices` to cover ALL loaded training writers (automatically setting `num_train_writers = len(train_writer_ids)` when `auto_num_train_writers: true` in config!).
      - Also support `eval_split` / `max_steps` / `finetune_only_primary_frac: float = 0.0` (e.g., `0.15` → final 15% of steps sample only from the primary BRUSH + IAM caches, skipping CVL if present, per Fable's curriculum!).

## 2. Multi-Corpus IAM/CVL Cache Builder (`src/handwriting/data/multi_corpus.py`)
- Add `ink_strokes_to_sample(strokes, text, writer_id, sample_id, *, source="inksight") -> CanonicalStrokeSample | None`:
  - Converts InkSight `list[list[[x, y]]]` pixel strokes (y-down) into a `(N, 4)` `CanonicalStrokeSample` using `smooth_savgol_strokes(window=5, polyorder=2)` and `canonicalize_points(..., y_down=True)`.
  - Drops empty strokes and drops InkSight repeat-loop stall outliers (`n_pts >= 480 and n_pts / max(1, len(text)) > 50`).
- Add `stitch_line_samples(word_samples: list[CanonicalStrokeSample], *, space_gap: float = 0.85, max_chars: int = 36) -> list[CanonicalStrokeSample]`:
  - Takes ordered single-word `CanonicalStrokeSample`s from the same writer & line (`word_pos` ascending) and groups them into multi-word phrase chunks of `2..N` words up to `max_chars` characters, joining text with `" "`.
  - Places each subsequent word horizontally at `prev_max_x + space_gap - word_min_x`, preserving each word's baseline `y=0` and `pen_up=1` terminal lift between words.
  - Note: returns empty list if fewer than 2 valid words.
- Add `build_extra_cache(samples, directory, *, reference_stats: ChannelStats, eps: float = 0.02, step: float = 0.10, workers: int = 1) -> Path`:
  - Fits every sample with `fit_stroke(..., w_bar=reference_stats.w_bar, ...)` and saves `strokes.npz` + `meta.json` in the exact same format expected by `CachedStrokeDataset`, reusing `reference_stats` (`w_bar`, `mean`, `std`) so it drops straight into the exact same normalization space as BRUSH `r2_abs` (enabling zero-mismatch warm-start from `champ_v2_static` or fresh v3 training!).

## 3. Velocity-Anchored Prior-Regularized LoRA (`src/handwriting/model/lora_tta.py`)
- Extend `adapt_writer_lora(...)` with strictly backwards-compatible optional defaults (`target_modules=None, anchor_weight=0.0, anchor_texts=None`):
  - `target_modules`: default `("qkv", "proj")` (existing behavior!). Also support `"ref_kv"` (adapting the `nn.Linear(d, 2*d)` inside `model.ref_kv` when `model.static_reference` is True!) and `"style_proj"` (adapting `model.style_proj`), so we can target `("ref_kv", "proj")` or `("ref_kv", "style_proj", "proj")`!
  - `anchor_weight > 0`: before optimizing (with base weights frozen), for a small pool of `anchor_texts` (default `["the quick", "brown fox", "hello world", "jumps over", "handwriting", "sample text"]`, or caller-supplied), pre-build anchor batches conditioned on `ref_samples` (using dummy target strokes of `len = max(16, len(t) * 8)` with fixed random noise `x0` and random `t ∈ [0.1, 0.9]`), record `v_frozen = model(x_t, t, ctx, mask)[0].detach()`. During each LoRA step, compute `v_adapted` on one anchor `(x_t, t, ctx, mask)` and add `anchor_weight * F.mse_loss(v_adapted, v_frozen)` to keep generator legibility anchored! (Clean, no extra target strokes needed, works even with `static_reference=True`!)
- Also wire `tta_target_modules` and `tta_anchor_weight` cleanly in `scripts/run_experiment.py` `score()` (optional config keys, default unchanged!).

## 4. Phase 3 Configs (`configs/v3_stage3_1_gate.yaml`, `configs/v3_main_45m.yaml`)
- `configs/v3_stage3_1_gate.yaml`: extends `champ_v2_static.yaml`, `exp_id: v3_stage3_1_gate`, `init_checkpoint: /vol/runs/champ_v2_static/checkpoints/champ_v2_static/model.pt`, `max_steps: 3000`, `pretrain_synthetic_steps: 0`, `train_k_min: 1`, `train_k_max: 10`, `derender_noise_prob: 0.35`, `auto_num_train_writers: true`, `extra_cache_dirs: [data/processed/cache/iam_r2_abs]`, `sampling: {nfe: 40, solver: euler, cfg_text: 2.0, cfg_style: 2.5, style_cfg_interval: null, decode_guardrails: false}`.
  - Note: in `load_initial_weights`, when `auto_num_train_writers` changes `style_encoder.classifier.weight` row count (e.g. 135 -> 435), gracefully skip loading `style_encoder.classifier.weight` (re-initializing only the writer-ID classification head while keeping the entire pretrained DiT + style encoder backbone!) when `allow_classifier_resize=True` (only during non-`eval_only` warm-start)!
- `configs/v3_main_45m.yaml`: extends `champ_v2_static.yaml`, `exp_id: v3_main_45m`, `model_args: {d: 512, depth: 12, heads: 8, max_ref_len: 1024, max_seq_len: 1280, static_reference: true, prefix_lm_mask: false, boundary_jitter: 0.08}`, `max_steps: 40000`, `batch_size: 64`, `micro_batch_size: 32`, `lr: 0.0003`, `warmup_steps: 1000`, `ema_decay: 0.999`, `pretrain_synthetic_steps: 2000`, `train_k_min: 1`, `train_k_max: 15`, `derender_noise_prob: 0.35`, `auto_num_train_writers: true`, `extra_cache_dirs: [data/processed/cache/iam_r2_abs]`, `sampling: {nfe: 40, solver: euler, cfg_text: 2.0, cfg_style: 2.5, style_cfg_interval: null, decode_guardrails: false}`.

## 5. Also Check `scripts/modal_runner.py`
- Make sure `scripts/modal_runner.py` rewrites `extra_cache_dirs` paths relative to `/vol` when running remotely (just like it does for `cache_dir`!) and passes `expected` check cleanly.

## 6. Verification
- Add `tests/test_stage3_v3.py` testing:
  1. `derender_noise` immutability, jitter, split_prob behavior.
  2. `ink_strokes_to_sample` + stall outlier rejection (`pts=511` dropped) + `stitch_line_samples` ordering & horizontal gap.
  3. `build_extra_cache` + `CachedStrokeDataset` reload + `CachedPairs` with `extra_cache_dirs` and variable `train_k_min..train_k_max`.
  4. `adapt_writer_lora` with `target_modules=("ref_kv", "proj")` and `anchor_weight=0.5` restores all base modules & lowers anchor drift.
  5. `load_initial_weights` with `allow_classifier_resize=True` warm-starts DiT weights cleanly when `num_train_writers` changes from 2 -> 5.
  6. `configs/v3_stage3_1_gate.yaml` and `configs/v3_main_45m.yaml` parse cleanly; 1-step `v3_main_45m` parameter count check (`~40–55M`).
- Run `ruff format --check` + `ruff check` on all touched files + `.venv/bin/pytest -q` (confirm 100% pass!).
