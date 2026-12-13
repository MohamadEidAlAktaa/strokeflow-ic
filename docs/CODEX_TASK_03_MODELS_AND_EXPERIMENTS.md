# Codex Engineering Task 03: Generative Models (MDN Baseline + StrokeFlow-IC DiT + LoRA TTA) & EXP-001..008 Harness

Read `docs/FABLE_SPEC_V1.md` and the existing `src/handwriting/` codebase before editing.
Do NOT modify `data/processed/` or `checkpoints/eval/`.

## Deliverables

### 1. R2 Flow-Matching & Character-Alignment Extensions (`src/handwriting/repr/r2_bezier.py`)
Keep existing `encode_r2` and `decode_r2` 100% backward-compatible, and add:
- `encode_r2_with_chars(sample, eps=0.02, corner_angle=50) -> tuple[np.ndarray, np.ndarray]`:
  - Returns `(tokens (T, 6), char_ids (T,))` where each Bézier draw segment gets the majority (or midpoint fallback) `char_id` from its source span `[i:j+1]`, and each move token gets the `char_id` of the stroke's starting point (`-1` if unaligned).
- `r2_to_continuous(tokens) -> np.ndarray`:
  - Converts `(T, 6)` `[dx3, dy3, alpha, beta, theta_out, move]` to wrap-free `(T, 7)` `[dx3, dy3, alpha, beta, cos(theta_out), sin(theta_out), move]` to eliminate the `+-pi` angle branch cut during linear Flow Matching interpolation.
- `continuous_to_r2(arr, move_thresh=0.5) -> np.ndarray`:
  - Converts `(T, 7)` back to valid `(T, 6)` tokens for `decode_r2`: clamps `alpha >= 0`, `beta >= 0`, recovers `theta_out = atan2(sin, cos)` safely (handling zero norm), thresholds `move = (arr[:, 6] > move_thresh)`, and ALWAYS forces `tokens[0, 5] = 1.0` so generated ODE samples never violate `decode_r2`'s first-token-move invariant.

### 2. Model Package (`src/handwriting/model/`)
All models must run cleanly on both CPU and Apple MPS (`bf16` autocast allowed for linear/attention ops when enabled; keep LayerNorm/RMSNorm/AdaLN in `fp32`; do NOT call `torch.compile`).

- `style_encoder.py` — **FactorizedStyleEncoder**:
  - Takes reference strokes (`in_dim=3` for R1 or `7` for R2) + mask; 4-layer 1D Conv/Transformer ($d=256$, ~2.5M params).
  - Outputs:
    - `s_global`: `(B, 32)` via attentive pooling over valid reference positions.
    - `moment_pred`: `(B, 4)` auxiliary linear head predicting canonical geometric moments `[slant, aspect, lift_ratio, baseline_slope]` (supervised when `moment_loss_weight > 0` for `EXP-007`).
    - `ref_feats`: `(B, T_ref, d)` token-level reference features.

- `duration.py` — **CharDurationPredictor & Soft Gaussian Alignment**:
  - `CharDurationPredictor(vocab_size, style_dim=32, hidden=192)`: lightweight 2-layer BiGRU/1D-Conv regressor (~0.2M params) mapping `(char_ids, s_global) -> log_durations` (log number of R1 steps or R2 tokens per character).
  - Loss: masked L1 `|log_pred - log(true_dur.clamp(min=1))|`.
  - `compute_char_durations(char_ids, text_len)` extracting ground-truth per-character token counts from `char_ids` (handling unaligned `-1` gracefully).
  - `build_alignment_track(char_ids_seq, durations, total_len, mode="soft_gaussian", boundary_jitter=0.0)`:
    - `mode == "soft_gaussian"`: Gaussian weights $q_{tj} \propto \exp(-\frac{(t - \mu_j)^2}{2\sigma_j^2})$ with $\mu_j$ at cumulative character midpoints and $\sigma_j = \max(0.5, 0.5 \cdot \ell_j)$, optional $\pm 15\%$ training boundary jitter on $\ell_j$; returns weighted embedding weights `q (B, T, M)` plus 2 scalar phase channels `tau_t = t / L` and within-character phase `phi_t in [0, 1]`.
    - `mode == "hard"`: hard segment assignment + `tau_t, phi_t`.
    - `mode == "none"`: uniform mean-pooled text embedding + `tau_t` only (for `EXP-004` ablation).

- `dit.py` — **StrokeFlowIC (Flow-Matching Infilling Stroke DiT)**:
  - Backbone (`DiT-small`): $d=384$, 8 layers, 6 heads, SwiGLU FFN ($\approx 2.67\times$), Rotary Position Embeddings (RoPE), AdaLN-Zero conditioned on `time_embed(t) + style_proj(s_global)` (~14M params).
  - **In-Context Span Infilling**:
    - Concatenates `[clean_ref_tokens (T_ref), x_t_target (T_tgt)]` along time with a binary `is_target` channel + text track `[ref_text_track, tgt_text_track]` + phase channels `[tau, phi]`.
    - During training: supports **reference-text dropout** (`ref_text_drop_prob=0.30` — zeroes `ref_text_track` so unsegmented prompts remain in-distribution) and **CFG style/condition dropout** (`cond_drop_prob=0.10`).
    - Total sequence length capped cleanly at `max_seq_len` (default 1024; ref prefix truncated cleanly to `max_ref_len` if needed).
  - **Pen-Lift Encoding Modes (`pen_mode`)** (for `EXP-003`):
    - `"dequantize"`: pen bit mapped to `2*p - 1 + U(-0.3, 0.3)` and jointly flow-matched with channel weight `lambda_p = 5.0`.
    - `"factorized"`: continuous FM on geometry channels only (`D - 1`), plus a separate linear BCE head predicting clean pen-lift logits from the final hidden states (weighted by `lambda_p = 5.0`).
  - **Loss Function**:
    - Rectified Flow velocity MSE loss on target span: $x_t = (1-t)x_0 + t x_1$, target velocity $u = x_1 - x_0$, with `lambda_p` weighting on pen channel (or BCE loss in factorized mode).
    - **Baseline-drift cumulative position loss**: compute clean estimate $\hat{x}_1 = x_t + (1-t) v_\theta$, take `cumsum` over `(dx, dy)` on target span, penalize `t * smooth_l1(cumsum_pred, cumsum_true)` with weight `pos_loss_weight=0.1` (prevents drift without destabilizing near $t=0$).
    - **Moment supervision loss** on `FactorizedStyleEncoder` (`moment_loss_weight`).
    - **Optional intra-writer variance / anti-collapse term** (`var_reg_weight`) when enabled.
  - **ODE Sampler (`sample(...)`)**:
    - Predicts target character durations via `CharDurationPredictor` -> builds target alignment track -> integrates from $x_0 \sim \mathcal{N}(0, I)$ to $t=1$ using Euler or Midpoint ODE (`nfe=12` default) with optional Classifier-Free Guidance (`cfg_scale=1.5`) -> decodes cleanly back to `CanonicalStrokeSample` (via `decode_r1` or `continuous_to_r2` + `decode_r2`)!

- `mdn_baseline.py` — **MDNBaseline (Track 0, EXP-001)**:
  - Compact style-conditioned 2-layer GRU + soft Gaussian attention over target characters + 20-component bivariate Gaussian MDN + Bernoulli pen-lift head (~2.5M–3.5M params) operating on R1 `(dx, dy, lift)`.
  - Includes clean teacher-forced NLL training step and autoregressive biased-temperature sampling (`bias=1.0`) back to `CanonicalStrokeSample`.

- `lora_tta.py` — **Few-Shot Prior-Regularized LoRA TTA (Track 3, EXP-008)**:
  - Wraps selected `nn.Linear` attention projections (`qkv`, `proj`) with Rank-4 LoRA (`LoRALinear`, zero-initialized `B` so initial function is identical!).
  - `adapt_writer_lora(model, ref_samples, steps=50, lr=1e-3, prior_weight=1e-2)`: fine-tunes ONLY LoRA parameters on the writer's $K$ reference samples (self-infilling / leave-one-out when $K > 1$, span-infill when $K = 1$) with L2 weight decay anchoring to zero, returning a context manager or state dict so base weights restore cleanly afterward.

### 3. Training & Experiment Runner (`scripts/run_experiment.py` + `configs/exp_001.yaml` .. `exp_008.yaml`)
- `scripts/run_experiment.py`:
  - Loads YAML config (`--config configs/exp_00X.yaml`) with CLI overrides (`--device`, `--max-steps`, `--eval-k`, `--max-eval-writers`, `--max-targets-per-writer`, `--no-ledger`, `--exp-id`).
  - Loads frozen BRUSH processed data (`data/processed/brush/`) and verifies `split_hash` against `experiments/brush_split_hash.json`.
  - Applies `PairConsistentAugmentor`, `CharacterDropoutCurriculum` (toggleable for `EXP-005`), and `DerenderingNoiseAugmentor` on training pairs.
  - Supports optional Stage-1 synthetic pretraining (`pretrain_synthetic_steps > 0`, `pretrain_synthetic_writers`, for `EXP-006`) before BRUSH fine-tuning!
  - Trains the configured model (`mdn_baseline` or `strokeflow_ic`), logs training throughput (it/s) and losses cleanly every N steps, saves checkpoint to `checkpoints/<exp_id>/model.pt`.
  - Runs automated evaluation on the frozen **val** K-shot manifest (or `test` when `--split test`) using `checkpoints/eval/htr.pt` and `checkpoints/eval/writer.pt`, generating:
    - Full Fable metrics JSON (`cer_overall`, `cer_seen`, `cer_unseen`, `unseen_to_seen_cer_ratio`, `writer_cos_sim`, `writer_top1`, `writer_top5`, `moment_err_*`, `intra_writer_diversity_ratio`, `train_time_s`, `infer_chars_per_sec`)
    - Side-by-side PNG visual audit grid at `outputs/<exp_id>/audit_grid.png` (showing 6 unseen-writer rows: `Real Ref | Generated Neutral | Generated Appearance | Real Held-Out GT`)
    - Appends immutable row to `experiments/ledger.jsonl` (unless `--no-ledger` is set).
  - For `EXP-008`, sweeps $K \in \{1, 3, 5, 10, 25\}$ comparing `0-shot ICL` vs `50-step LoRA-4 TTA` and outputs `outputs/exp_008/adaptation_curve.json` + plot PNG!
- Create clean YAML configs `configs/exp_001.yaml` through `configs/exp_008.yaml` implementing Fable's exact ablation matrix from `docs/FABLE_SPEC_V1.md` §5 (plus `exp_002_r1.yaml` and `exp_002_r2.yaml`, `exp_003_deq.yaml` and `exp_003_fact.yaml`, etc., clearly named!).

### 4. Unit Tests (`tests/test_models.py`)
- Tests R2 char alignment & wrap-free `r2_to_continuous` / `continuous_to_r2` across $\pm\pi$ angles.
- Tests `FactorizedStyleEncoder`, `CharDurationPredictor`, and all 3 `build_alignment_track` modes.
- Tests `MDNBaseline` forward, loss, backward, and sampling.
- Tests `StrokeFlowIC` forward, loss, backward, and ODE sampling across R1 & R2 and `dequantize` & `factorized` pen modes.
- Tests `LoRALinear` zero-init equivalence, adaptation step, and exact clean weight restoration.
- End-to-end 2-step smoke run of `scripts/run_experiment.py` (with `--no-ledger`, synthetic temp data) verifying checkpoint, metrics JSON, and audit grid PNG.

## Acceptance Gate
- All existing 80 tests + all new tests pass under `.venv/bin/pytest -q` (0 failures, 0 NaNs).
- `ruff check src tests scripts` and `ruff format --check src tests scripts` pass cleanly.
- Print parameter counts of `MDNBaseline` and `StrokeFlowIC` + test summary.
