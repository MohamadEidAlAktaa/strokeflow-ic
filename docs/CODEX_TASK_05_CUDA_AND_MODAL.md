# Codex Engineering Task 05: CUDA bf16 Support, Uniform-t Config Updates & Parallel Modal Runner (`scripts/modal_runner.py`)

Read `docs/FABLE_AUDIT_V2.md`, `scripts/run_experiment.py`, `scripts/gate0_overfit.py`, and `configs/exp_*.yaml` first.
Do NOT modify `checkpoints/eval/` or `data/processed/brush/splits.json`.

## Background
- Gate 0 on `r2_abs` just **PASSED** (`8.57%` CER, `flow_blind_ratio = 0.00035`, `writer_cos_sim = 0.391`) when switching `timestep_sampling` from `logit_normal` to `uniform` (`nfe=50, solver=euler`).
- We now have access to Modal (`modal 1.4.2`, active profile `cs312-f26`) to accelerate Gate 1 and run the `EXP-001`–`EXP-008` ablation arms in parallel on CUDA GPUs (`L40S` / `A10G`).

## Deliverables

### 1. First-Class CUDA Support (`scripts/run_experiment.py`, `scripts/gate0_overfit.py`, `scripts/train_eval_models.py`, `src/handwriting/`)
- Allow `--device choices=["cpu", "mps", "cuda"]` and auto-detect `"cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")`.
- Enable `torch.autocast("cuda", dtype=torch.bfloat16)` when `device == "cuda"` and `amp_bf16` is enabled (and `torch.backends.cuda.matmul.allow_tf32 = True`), plus `torch.cuda.synchronize()` for accurate training/inference/adaptation timings.
- Audit `src/handwriting/model/` and `src/handwriting/eval/` to ensure zero `"mps"`-only assumptions break on `"cuda"` (e.g., `ctc_loss` stays CPU float32 and transfers back cleanly; `dit.py` keeps LayerNorm/RoPE/AdaLN/velocity/pen in fp32).
- Add optional `--output-root` (default `.`) or clean handling so `run_experiment.py` works identically locally and inside a Modal container writing to `/vol/runs/<exp_id>/`.
- Add optional `--eval-nfe` / `--eval-cfg-text` / `--eval-cfg-style` overrides on `run_experiment.py` (and allow sampling at `cfg_text` / `cfg_style` sweeps if desired!).

### 2. Update Experiment Configs to Gate-0-Proven Defaults (`configs/`)
- Update `configs/exp_002_r2_abs.yaml` and `configs/exp_002_r1_abs.yaml` to use:
  - `timestep_sampling: uniform`
  - `sampling: {nfe: 40, solver: euler, cfg_text: 1.5, cfg_style: 1.5}` (and add a clean `gate1_r2_abs.yaml` with `max_steps: 3000`, `batch_size: 64`, `micro_batch_size: 64`, `lr: 0.0005`, `audit_every: 500`, `sampling: {nfe: 40, solver: euler, cfg_text: 1.5, cfg_style: 1.5}` — plus evaluates BOTH `cfg=(1.0, 1.0)` and `cfg=(1.5, 1.5)` or `cfg=(2.0, 2.0)` cleanly if configured!).
- Add updated absolute-coordinate ablation configs on top of `r2_abs` (`configs/exp_003_deq_abs.yaml`, `configs/exp_003_fact_abs.yaml`, `configs/exp_004_hard_abs.yaml`, `configs/exp_004_soft_abs.yaml`, `configs/exp_004_none_abs.yaml`, `configs/exp_005_on_abs.yaml`, `configs/exp_005_off_abs.yaml`, `configs/exp_006_synth_abs.yaml`, `configs/exp_006_brush_abs.yaml`, `configs/exp_007_on_abs.yaml`, `configs/exp_007_off_abs.yaml`, `configs/exp_008_abs.yaml`) all inheriting `r2_abs` + `uniform` $t$ + `3000` steps so the entire Fable EXP-001..008 matrix runs cleanly and apples-to-apples on Modal!
- Also update `configs/exp_001.yaml` (`MDNBaseline` on R1) so it supports `max_steps: 3000` cleanly on CUDA (`batch_size: 32, micro_batch_size: 16`)!
- Keep all existing `configs/exp_001.yaml` .. `exp_008.yaml` backward-compatible with `tests/test_models.py`!

### 3. Frugal Parallel Modal Runner (`scripts/modal_runner.py`)
Build a clean, self-contained Modal v1.4 script (`scripts/modal_runner.py`) compatible with `modal 1.4.2`:
- App name: `handwriting-research`
- Persistent Volume: `modal.Volume.from_name("handwriting-research-vol", create_if_missing=True)` mounted at `/vol`.
- Container Image: `modal.Image.debian_slim(python_version="3.12")` installing `torch`, `numpy`, `scipy`, `einops`, `scikit-learn`, `pymupdf`, `pillow`, `matplotlib`, `pyyaml`, `svgwrite`, `pytest` (using official PyTorch CUDA wheels or default `pip_install` — standard `pip_install("torch", ...)` installs CUDA 12 PyTorch cleanly on Linux!), and adding local project files (`src/`, `scripts/`, `configs/`, `pyproject.toml`, `experiments/brush_split_hash.json`) via `add_local_dir` / `add_local_file` with `PYTHONPATH=/app/src`!
- **One-time Data Sync (`sync_data`)**: local helper in `@app.local_entrypoint()` using `vol.batch_upload(force=False)` to upload:
  - `data/processed/brush` -> `/vol/data/processed/brush`
  - `data/processed/cache` -> `/vol/data/processed/cache`
  - `checkpoints/eval` -> `/vol/checkpoints/eval`
  (Skips already-uploaded files when `force=False` — fast and idempotent!)
- **Remote GPU Worker (`run_experiment_remote`)**:
  - `@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=2400)` (hard 40-min safety timeout; ephemeral containers, zero idle pools).
  - Runs `scripts/run_experiment.py` inside `/app` pointing `--data-dir /vol/data/processed/brush`, `--cache-dir /vol/data/processed/cache`, `--eval-dir /vol/checkpoints/eval`, `--device cuda`, `--no-ledger` (ledger is appended locally after downloading verified results!), writing outputs to `/vol/runs/<exp_id>/outputs/<exp_id>` and checkpoints to `/vol/runs/<exp_id>/checkpoints/<exp_id>`, commits volume (`vol.commit()`), and returns `(exp_id, metrics_dict, remote_output_files_bytes)` (specifically returning `metrics.json`, `config.yaml`, `audit_grid.png`, and optional `adaptation_curve.json` / `adaptation_curve.png` directly in the return payload or downloading from the volume so local `outputs/<exp_id>/` is ALWAYS populated automatically!).
- **Local Entrypoint (`main`)**:
  - Arguments: `--configs` (comma-separated list of YAML config paths, e.g., `configs/gate1_r2_abs.yaml` or `configs/exp_002_r2_abs.yaml,configs/exp_002_r1_abs.yaml,configs/exp_001.yaml`), `--sync-only` (bool), `--skip-sync` (bool), `--max-steps` (optional int override), `--max-targets-per-writer` (default `15`), `--split` (`val` or `test`, default `val`), `--exp-suffix` (optional string), `--append-ledger` (bool, default True).
  - Fans out all configs in parallel using `run_experiment_remote.starmap(...)`!
  - Saves returned artifacts (`metrics.json`, `config.yaml`, `audit_grid.png`, `adaptation_curve.*`) into local `outputs/<exp_id>/`, optionally appends verified rows to local `experiments/ledger.jsonl` (using current local git commit SHA!), and prints a clean comparison Markdown table of all completed arms (`exp_id`, `cer_overall`, `cer_seen`, `cer_unseen`, `unseen/seen`, `writer_top1`, `writer_cos_sim`, `moment_err_baseline`, `train_time_s`)!

### 4. Tests (`tests/test_modal_and_cuda.py`)
- Verify `run_experiment.py` parses `--device cuda` cleanly, all new `configs/*_abs.yaml` and `configs/gate1_r2_abs.yaml` load and validate cleanly with `read_config`, and `scripts/modal_runner.py` imports cleanly with valid Modal 1.4 API signatures (no remote Modal call inside pytest!).
- Verify all existing 125 tests + new tests pass under `.venv/bin/pytest -q` and `ruff check` / `ruff format --check` pass cleanly.

## Acceptance Gate
- `.venv/bin/pytest -q` 100% green (0 failures).
- `ruff check src tests scripts` and `ruff format --check src tests scripts` 100% clean.
- Do NOT launch Modal jobs during Codex execution — I will run `--sync-only` and Gate 1 on Modal right after reviewing your output.
