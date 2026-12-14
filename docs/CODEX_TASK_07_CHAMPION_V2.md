# Codex Engineering Task 07: Champion v2 (EMA, Heun ODE, Guidance-Interval Style CFG, Rank-8 LoRA, Bootstrap CIs) & End-to-End PDF/Photo Synthesis CLI

Read `docs/FABLE_AUDIT_V4_CHAMPION.md` carefully before editing.
Preserve all existing 160 tests cleanly. Do NOT touch `checkpoints/eval/` or `data/processed/brush/splits.json`, and do NOT invoke Modal remotely.

## Deliverables

### 1. Sampler & Model Upgrades (`src/handwriting/model/dit.py`, `conditioning.py`, `lora_tta.py`)
1. **Heun 2nd-Order ODE Solver (`solver="heun"`)**:
   - Support `solver in ("euler", "midpoint", "heun")` in `StrokeFlowIC._sample_tokens`:
     - At step `t -> t + dt` (consuming 2 evaluations per Heun step, or 1 Euler step on an odd remaining evaluation):
       `v1, p1 = field(x, t)`
       `x_euler = x + v1 * dt`
       `v2, p2 = field(x_euler, t + dt)`
       `x = x + 0.5 * (v1 + v2) * dt`
2. **Guidance-Interval Style CFG (`style_cfg_interval: tuple[float, float] | None = None`)**:
   - When `style_cfg_interval = (t_lo, t_hi)` (e.g., `(0.2, 0.8)`): apply `cfg_style` ONLY when `t_lo <= time <= t_hi`, and use effective `style_scale = 1.0` outside `[t_lo, t_hi]` while keeping `cfg_text` active across the full trajectory!
   - When `cfg_style == 1.0` outside the interval (and `cfg_text != 1.0`), skip the 3rd branch or reuse `[empty, content]` cleanly!
3. **Configurable `joint_fm` Pen Threshold (`pen_threshold` in `_sample_tokens` / `StrokeFlowIC`)**:
   - For `pen_mode == "joint_fm"`, allow passing `pen_threshold` (default `0.0`) so `x[..., -1] = (x[..., -1] > pen_threshold).float()` can be tuned on val.
4. **Evenly Sub-Sampled Multi-Phrase Reference Selection (`ConditionedGenerator.prompt`)**:
   - When `K` reference samples exceed `max_ref_len` tokens (e.g., `K = 10` or `25`), instead of always truncating to only the first 1–2 phrases in the DiT prefix, keep `style_encoder` pooling over ALL `K` phrases AND when building the DiT prefix of length `<= max_ref_len`, interleave/distribute slices proportionally across references (or round-robin phrases up to `max_ref_len`) so large `K` doesn't suffer truncation degradation! Keep deterministic behavior for `random_ref_window=False`!
5. **Upgraded Prior-Regularized Rank-8 LoRA TTA (`src/handwriting/model/lora_tta.py`)**:
   - Support configurable `rank=4` (backward-compatible default, set `rank=8` in Champion configs), `steps=100` (set `200` in Champion), `lr=1e-3`, and **`1/K`-scaled L2 prior anchor**: `effective_prior = prior_weight / max(1, len(ref_samples))` applied cleanly as `effective_prior * sum((p**2).sum() for p in lora_params)` (preventing $K=1$ overfitting while letting $K=10\text{–}25$ adapt deeply!).

### 2. Widened Synthetic Writer Pretraining (`src/handwriting/data/synthetic.py` & `scripts/run_experiment.py`)
- Add `widened_style: bool = False` option to `SyntheticWriterGenerator`:
  - When `True`, widen orthogonal global style factor ranges: `slant_deg ~ U(-24, 24)`, `aspect ~ U(0.65, 1.45)`, `spacing ~ U(-0.08, 0.35)`, `curvature_gain ~ U(0.6, 1.6)`, `x_height_ratio ~ U(0.75, 1.30)`, balanced `join_mode in ("none", "partial", "full")`.
- Ensure `pretrain_synthetic_writers: 2000` in `scripts/run_experiment.py` builds/caches synthetic samples efficiently (e.g., lazily generating on demand per writer rather than eagerly precomputing 2,000 × 20 phrases before step 1, capping per-writer cached synthetic phrases to e.g. 6–8 so memory stays tiny and step 1 starts in < 5 seconds!).

### 3. EMA (`ema_decay`), Writer-Level Bootstrap 95% CIs & Diagnostics (`scripts/run_experiment.py` & `src/handwriting/eval/suite.py`)
- **EMA Weights (`ema_decay: float = 0.0`, set `0.999` in Champion v2)**:
  - Maintain shadow EMA weights updated after each optimizer step (`ema = decay * ema + (1 - decay) * param`, with warmup `min(decay, (1 + step) / (10 + step))`).
  - Save both `state_dict` and `ema_state_dict` in `model.pt`; evaluate using EMA weights when `ema_decay > 0` (and load `ema_state_dict` automatically in `--eval-only` when present!).
- **Writer-Level Bootstrap 95% CIs (`writer_bootstrap_cis` in `src/handwriting/eval/suite.py`)**:
  - Resample writers with replacement (`n_boot=1000`, `seed=42`) to compute `[lo, hi]` 95% confidence intervals for `cer_overall`, `cer_unseen`, `writer_top1`, `writer_cos_sim`, `moment_err_slant`! Store cleanly as flat numeric keys (e.g. `cer_overall_ci_lo`, `cer_overall_ci_hi`, `writer_top1_ci_lo`, `writer_top1_ci_hi`, `writer_cos_sim_ci_lo`, `writer_cos_sim_ci_hi`, `moment_err_slant_ci_lo`, `moment_err_slant_ci_hi`) so `append_ledger_row`'s numeric-metrics schema stays 100% happy!
- **Oracle-Duration CER & Real-Human Slant Diagnostic**:
  - Add optional `oracle_duration_diag: bool = False` in `run_experiment.py` (enabled in Champion configs): computes `oracle_dur_cer_overall` (sampling with ground-truth per-character durations on val to isolate duration vs. geometry error!) and `real_gt_slant_err` (mean slant difference between real held-out GT and real reference phrases of the same writer!).

### 4. Wave 2 Champion Configs (`configs/`)
- `configs/champ_v2_static.yaml` (Arm A — Primary Champion v2):
  - `extends: w1_base.yaml`, `exp_id: champ_v2_static`
  - `model_args`: `static_reference: true`, `prefix_lm_mask: false`, `max_ref_len: 384`, `max_seq_len: 640`, `boundary_jitter: 0.10`
  - `character_dropout: true`
  - `widened_synthetic_style: true`, `pretrain_synthetic_steps: 3000`, `pretrain_synthetic_writers: 2000`
  - `max_steps: 12000`, `batch_size: 64`, `micro_batch_size: 64`, `lr: 0.0003`, `warmup_steps: 500`, `ema_decay: 0.999`
  - `sampling`: `nfe: 40`, `solver: heun`, `cfg_text: 1.5`, `cfg_style: 2.5`, `style_cfg_interval: [0.2, 0.8]`, `decode_guardrails: false`
  - `cfg_sweep: [[1.5, 1.5], [1.5, 2.5], [1.5, 3.0], [2.0, 2.5]]`
  - `oracle_duration_diag: true`
- `configs/champ_v2_prefix.yaml` (Arm B — Controlled Prefix-LM Comparison at matched wall-clock):
  - `extends: champ_v2_static.yaml`, `exp_id: champ_v2_prefix`
  - `model_args`: `static_reference: false`, `prefix_lm_mask: true`
  - `pretrain_synthetic_steps: 2000`, `max_steps: 8000` (matched ~25-min L40S wall-clock vs `champ_v2_static`'s 12k steps!)
- `configs/champ_v2_kshot_lora8.yaml`:
  - `extends: champ_v2_static.yaml`, `exp_id: champ_v2_kshot_lora8`
  - `eval_only: true`, `cfg_sweep: []`, `sweep_k: [1, 3, 5, 10, 25]`
  - `tta_rank: 8`, `tta_steps: 200`, `tta_lr: 0.001`, `tta_prior_weight: 0.05`
  - `init_checkpoint: /vol/runs/champ_v2_static/checkpoints/champ_v2_static/model.pt`
  - Support `--init-checkpoint` CLI override in `scripts/modal_runner.py` AND `scripts/run_experiment.py` so we can point `champ_v2_kshot_lora8` at whichever arm (A or B) wins our pre-registered val selection rule, and evaluate ONCE on `--split test`!

### 5. End-to-End Real PDF Stylus & Paper Photo Synthesis CLI (`scripts/synthesize_from_sample.py`)
Build a clean, practical CLI script:
```bash
.venv/bin/python scripts/synthesize_from_sample.py \
  --reference path/to/notes.pdf_or_photo.png \
  --ref-text "transcript of reference line(s)" \
  --target-text "Arbitrary new text to synthesize in this style" \
  --checkpoint checkpoints/champ_v2/model.pt \
  --htr-checkpoint checkpoints/eval/htr.pt \
  --out-dir outputs/demo \
  --adapt-steps 100 --adapt-rank 8
```
- Uses `ingest_reference(path, transcript=ref_text)` (handling PDF open vector paths, GoodNotes/Notability filled pressure-brush polygons, AND paper/stylus photos via `SkeletonTrajectoryDerenderer`!).
- Aligns unsegmented reference lines via our trained `OnlineCTCHTR` Viterbi forced aligner (`align_reference`).
- Optionally runs Rank-8 LoRA TTA (`--adapt-steps > 0`).
- Generates target text line-by-line (wrapping long text cleanly by character width!), exports BOTH:
  - `outputs/demo/synthesized.svg` (crisp vector ink)
  - `outputs/demo/synthesized_appearance.png` (physical pen renderer matching the reference's extracted `AppearanceProfile` nib width & ink color!)
  - `outputs/demo/comparison.png` (side-by-side reference vs generated preview!)

### 6. Unit Tests (`tests/test_champion_v2.py`)
- Test Heun solver, guidance-interval style CFG (confirming `style_scale == 1.0` outside `[0.2, 0.8]`), EMA shadow update & restoration, Rank-8 LoRA `1/K` prior scaling, writer-level bootstrap CIs, widened synthetic writers, all 3 new Wave 2 configs (`champ_v2_static`, `champ_v2_prefix`, `champ_v2_kshot_lora8`), and end-to-end `synthesize_from_sample.py` on BOTH a real generated GoodNotes filled-polygon PDF AND a raster PNG photo!

## Acceptance Gate
- `.venv/bin/pytest -q` 100% green (all existing 160 tests + all new tests, 0 failures).
- `ruff check src tests scripts` and `ruff format --check src tests scripts` 100% clean.
- Do NOT invoke remote Modal jobs inside Codex.
