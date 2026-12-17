# Codex Task 11 — StrokeFlow-IC v3.1 Targeted Upgrades & Checkpointing

Stage 3.1a diagnostics revealed three exact bottlenecks:
1. `conditioning.py` masks `' '` to duration 0 and uses an uncontextualized `nn.Embedding`, so `"are the"` and `"arethe"` produce the exact same alignment track (collapsing word spaces on generated lines).
2. `v3_main_45m.yaml` had `max_ref_len=1024, max_seq_len=1280` (`max_target_len=256`), dropping 33.7% of stitched IAM lines, and `sample_many` didn't let `style_encoder` pool all `K` words when Char-RAG passes a subset.
3. Single IAM words are tight-cropped to 64px regardless of ascenders/descenders, so per-word `p10..p90` canonicalization inflates lowercase-only words ~2x. Also `derender_noise` was applied to targets (`0.25 * noise_prob`), and long runs lacked periodic checkpointing/resume + longer Modal timeouts.

Implement ONLY the minimal, clean, strictly backward-compatible changes below. Preserve all existing `v2` checkpoint loading and all 221 existing tests.

## 1. Contextual Text Encoder, Word Boundaries & Full-K Style Pooling (`src/handwriting/model/conditioning.py`, `src/handwriting/model/dit.py`, `src/handwriting/model/mdn_baseline.py` if needed)
- Add optional keyword arguments to `ConditionedGenerator.__init__` and `StrokeFlowIC.__init__` (defaulting to legacy `v2` behavior so no state-dict keys are added when disabled):
  - `text_encoder_layers: int = 0`
  - `word_boundary_embed: bool = False`
- When `text_encoder_layers > 0`, build `self.text_encoder` (a `nn.ModuleList` of `text_encoder_layers` masked residual blocks: `Conv1d(text_dim, text_dim, 5, padding=2) -> GELU -> Conv1d(text_dim, text_dim, 1)` + `LayerNorm(text_dim)`, zeroing padded positions `batch.text == 0` before and after each block).
- When `word_boundary_embed=True` and `" " in self.vocab.ids`, add `self.boundary_embed = nn.Embedding(4, text_dim)` indexed by `prev_is_space + 2 * next_is_space` (computed over `batch.text` before masking out spaces; 0 on padding tokens, 0 if out of bounds).
- In `target_track`, compute `h_text = self.embedding(batch.text)`, apply `self.text_encoder` (if present, WITH `' '` tokens still active so adjacent letters see spaces and cursive neighbors!), add `self.boundary_embed` (if present, masked to `batch.text != 0`), then expand `q @ h_text`. Keep space duration masking (`ink = valid & (batch.text != space_id)`) untouched.
- In `sample_many` (and `prompt` / `encode_prompt`), add optional keyword argument `style_refs=None` (default `None`). When `style_refs` is passed to `sample_many`, `style_encoder` computes `(style, moments)` over the concatenation of ALL `style_refs` (untruncated), while `ref_samples` (truncated only by `max_ref_len` if needed) supplies the DiT prefix and `local features` gathered from `style_encoder(batch.ref, batch.ref_mask)`. When `style_refs is None`, keep exact existing behavior bit-for-bit.

## 2. Typographic Single-Word Canonicalization (`src/handwriting/data/multi_corpus.py`)
- Add `TYPOGRAPHIC_SPANS` (BRUSH train empirical `p05, p95` medians in y-up coordinates):
  - `(False, False): (0.026, 0.957)`
  - `(True, False): (-0.030, 1.096)`
  - `(False, True): (-0.392, 0.934)`
  - `(True, True): (-0.168, 1.144)`
- `ASCENDERS = frozenset("bdfhkltABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")`, `DESCENDERS = frozenset("gjpqy,;")`.
- Add `canonicalize_word_typographic(xy, lifts, text, *, widths=None, y_down=True, spans=None) -> tuple[np.ndarray, dict]`:
  - If `" "` in `text.strip()` or `len(xy) < 5`, delegate to `canonicalize_points`.
  - Otherwise convert `y = -xy[:, 1]` if `y_down` else `xy[:, 1]`, compute `lo_raw, hi_raw = np.percentile(y, [5, 95])`, look up `(lo_tgt, hi_tgt) = (spans or TYPOGRAPHIC_SPANS)[(has_asc, has_desc)]`.
  - If `hi_raw - lo_raw < 1e-6`, delegate to `canonicalize_points`.
  - Scale isotropically by `scale = (hi_tgt - lo_tgt) / (hi_raw - lo_raw)`, shift `x` by `xy[0, 0]`, shift `y` so `lo_raw -> lo_tgt` (`y_norm = (y - lo_raw) * scale + lo_tgt`). Return `(N, 4)` float32 `[x_norm, y_norm, w_norm, lifts]` (with `lifts[-1] = 1`) and `meta` dict containing `baseline_y`, `x_height = 1 / scale`, `raw_scale = scale`, `origin_x`, `y_down`, `nib_width_px`, `typographic_key = (has_asc, has_desc)`.
- Add `typographic_norm: bool = False` to `ink_strokes_to_sample` (default `False` for full backward compatibility).

## 3. Clean Target Noise, Periodic Checkpointing & Resume (`scripts/run_experiment.py`, `scripts/modal_runner.py`, `configs/v3_main_45m.yaml`)
- In `scripts/run_experiment.py`:
  - Add config defaults: `derender_noise_target_prob: 0.0`, `derender_noise_jitter_std: 0.012`, `derender_noise_split_prob: 0.06`, `derender_noise_handle_noise: 0.02`, `save_every: 0`, `resume_checkpoint: None`. Also add `--resume-checkpoint` CLI flag.
  - Apply `derender_noise` to `target` with probability `cfg["derender_noise_target_prob"]` (default `0.0` — NO target corruption!), passing `jitter_std`, `split_prob`, `handle_noise`.
  - Add periodic saving inside `train(...)` (when `save_every > 0` and `step % save_every == 0` and `step < limit`, via an optional `on_save(step, optimizer)` callback):
    - Write weights-only `checkpoint / f"model_step_{step:06d}.pt"` atomically (`.tmp` + `os.replace`) with exact same keys as `model.pt` (`state_dict`, optional `ema_state_dict`, `tokens`, `config`, `steps`, `split_hash`) so `load_generator(..., weights_only=True)` loads it directly.
    - Write overwritten `checkpoint / "latest_resume.pt"` atomically with the weights + `optimizer_state_dict`, `ema_state_dict`, `step`, `phase_synthetic` (`bool`), `train_time_s`, `rng_state` (python + numpy + torch + cuda if available).
  - Support `resume_checkpoint` (or `auto_resume` if `checkpoint / "latest_resume.pt"` exists when `--resume-checkpoint auto` is passed): allow `output` and `checkpoint` dirs to already exist when resuming, load `model`, `ema`, `optimizer`, `step`, and `train_time_s` (skipping completed synthetic steps and continuing from exact `step` and cosine LR!). Note: validate `split_hash` and `tokens` match.
- In `scripts/modal_runner.py`:
  - Bump `@app.function(..., timeout=43200)` (12 hours).
  - Add optional `gpu: str = "L40S"` and `resume: bool = False` and `save_every: int | None = None` params to `main(...)`. Use `run_experiment_remote.with_options(gpu=gpu)` when dispatching. When `resume=True`, pass `--resume-checkpoint auto` into `run_experiment_remote` (note: do not reject `output` already existing on `/vol`, only keep duplicate local output check when not resuming).
  - While `subprocess.run(command, ...)` executes inside `run_experiment_remote`, run a lightweight daemon thread that calls `vol.commit()` every 600s (stopping cleanly via `threading.Event` in a `finally:` block, catching & logging any transient commit exception without aborting training) so periodic checkpoints persist across any preemption.
  - Ensure `save_result` validates `save_every` / `resume_checkpoint` cleanly. (Update `test_modal_paths_and_dynamic_head` if `with_options` is mocked or only call `with_options` when `gpu != "L40S"` so existing mock works untouched!)
- In `configs/v3_main_45m.yaml` (keeping `max_steps: 40000`, `train_k_max: 15`, `solver: euler`, `extra_cache_dirs: [data/processed/cache/iam_r2_abs]` so `test_stage3_v3.py` assertions continue passing, and `40M <= params <= 55M`):
  - `max_ref_len: 1024`, `max_seq_len: 1536`
  - `text_encoder_layers: 2`, `word_boundary_embed: true`
  - `derender_noise_prob: 0.25`, `derender_noise_target_prob: 0.0`, `derender_noise_jitter_std: 0.008`, `derender_noise_split_prob: 0.03`
  - `corpus_weights: [2.0, 1.0]`
  - `save_every: 5000`, `audit_every: 2500`, `cfg_sweep: []`

## 4. Tests
- Add concise tests in `tests/test_stage3_v3.py` covering:
  1. `text_encoder_layers=2, word_boundary_embed=True` produces distinct `target_track` tensors for `"are the"` vs `"arethe"` (and `0` layers has zero new state_dict keys).
  2. `sample_many(ref_samples, ["hi"], style_refs=larger_pool)` uses `larger_pool` for global style while keeping `ref_samples` as the prefix.
  3. `canonicalize_word_typographic` places `"the"` higher than `"use"` and `"you"` below baseline, while preserving multi-word delegation to `canonicalize_points`.
  4. `derender_noise_target_prob=0.0` leaves targets bit-for-bit identical even when `derender_noise_prob=1.0`.
  5. `save_every` writes weights-only `model_step_000001.pt` (loadable with `weights_only=True`) and `latest_resume.pt`, and resuming from step 1 to step 2 succeeds and updates `steps == 2`.
- Run `.venv/bin/pytest -q` and report exact pass count, modified files, and parameter count of `v3_main_45m`.
