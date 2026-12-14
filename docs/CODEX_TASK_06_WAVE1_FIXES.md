# Codex Engineering Task 06: Fable Audit v3 — Joint-FM Pen Channel, Prefix-LM Attention, BNNeck+ArcFace+SupCon Style Encoder & Wave 1 Configs (W1–W6)

Read `docs/FABLE_AUDIT_V3.md` carefully before editing. Every architectural change below directly implements Fable Audit v3.
Keep all existing 147 unit tests passing (backward-compatible defaults for legacy configs!), and do NOT modify `checkpoints/eval/` or `data/processed/brush/splits.json`.

## Deliverables

### 1. Upgraded `FactorizedStyleEncoder` (`src/handwriting/model/style_encoder.py`)
Add clean opt-in upgrades (preserving backward compatibility when `style_dim=32, bn_neck=False` for legacy configs, while defaulting cleanly or enabling via `bn_neck=True, style_dim=128, num_train_writers=135` in Wave 1 configs):
- **Mean + Std attentive pooling**: compute attentive weighted `mean` AND `std` over valid reference tokens (`2*d` pooled vector, just like our 90.3% Top-1 `OnlineWriterEncoder`!).
- **BNNeck (`bn_neck=True`)**: apply `nn.BatchNorm1d(2*d)` -> `nn.Linear(2*d, style_dim)` -> `nn.BatchNorm1d(style_dim, affine=False)` (gracefully bypassing BN when `self.training and B == 1` to stay batch-size-1 safe!) -> `s_global` (`F.normalize(style, dim=-1)` for metric heads; projected into DiT AdaLN!).
- **Writer-ID ArcFace head** (when `num_train_writers > 0`): cosine classifier `F.linear(emb, F.normalize(W))` with configurable `scale=24.0`, `margin=0.25` (with linear margin warmup `0 -> margin` over first `500` steps to guarantee zero hypersphere collapse!).
- **In-batch Supervised Contrastive Loss (`supcon_loss(emb1, emb2, writer_ids, temp=0.1)`)**:
  - Computes symmetric InfoNCE / SupCon between two disjoint reference views of the same writer (e.g., splitting a writer's $K$ reference samples into two halves `ref_a` and `ref_b`, OR using `ref` vs another same-writer sample in batch!) so unseen-writer generalization is directly optimized alongside ArcFace!
- **Moment head (`self.moments(emb)`)**: predicts 4 geometric moments `[slant/15, aspect, lift_ratio, baseline_slope]` cleanly from the unit-normalized `emb`.

### 2. Upgraded `StrokeFlowIC` DiT (`src/handwriting/model/dit.py` & `conditioning.py`)
Implement all Fable Audit v3 fixes cleanly while maintaining backward compatibility:
1. **Joint-FM Pen Channel (`pen_mode="joint_fm"`)** (Primary design A*):
   - Includes the binary move/lift target directly as the final continuous flow channel: `m_target = 2 * pen - 1` in `{-1.0, +1.0}` with **NO dequantization noise** (`noise_eps=0.0` default)!
   - Loss on the pen flow channel: `lambda_m * mean((v_pen - (m_target - x0_pen))^2)` (default `lambda_m = 3.0`).
   - Also computes an optional auxiliary `t^2`-weighted clean BCE head (`aux_pen_bce=True`) on the denoised hidden state if enabled, while primary decoding uses `move = (x_1[..., -1] > 0.0)`!
   - Log `lift_rate@x1` (fraction of predicted tokens with `move == 1`) during evaluation!
2. **Clean-Classifier Pen Mode (`pen_mode="clean_bce"` for Arm W2)**:
   - Geometry-only Flow Matching (`flow_dim = D - 1`), with BCE pen head weighted by **`t^2`** (eliminating low-$t$ hedging!) and evaluated at clean `t = 1.0` after ODE integration (`field(x_final, 1.0)`) using calibrated threshold **`pen_threshold` = `0.09` (empirical prior $\pi$) or configurable**!
3. **Full Joint Prefix-LM Attention (`static_reference=False` + `prefix_lm_mask=True`)**:
   - Concatenate `[ref_prefix (clean, with t=1 time embedding!), target (noisy, with t time embedding)]` and pass BOTH through all DiT blocks!
   - Build a clean 2D boolean `attn_mask (B, 1, R+T, R+T)` where:
     - Reference tokens (`0..R-1`) attend ONLY to valid reference tokens (`ref -> ref`, **blocked from seeing noisy target `ref ↛ tgt`**!).
     - Target tokens (`R..R+T-1`) attend to ALL valid reference + target tokens (`tgt -> ref ∪ tgt`)!
   - Apply `AdaLN-Zero` modulation using `t = 1.0` for the reference prefix tokens and `t` for the target tokens!
   - Keep `static_reference=True` working cleanly for Arm **W4** (ablation comparing joint prefix-LM attention vs shallow cross-attention!).
4. **Style Losses & Differentiable $\hat{x}_1$ Moment Loss**:
   - Wire `writer_id_loss_weight` (ArcFace, default `0.5` in Wave 1), `supcon_loss_weight` (default `0.2`), `moment_loss_weight` (default `0.3` on `s_global` + differentiable moments on clean estimate $\hat{x}_1$ weighted by `t`!).
   - Log `style_train_top1` (batch training accuracy of the ArcFace head!) on every training log line so we immediately see it hit `> 90%` by step 2,000!
5. **Independent Dual-CFG Dropout**:
   - Support independent `text_drop_prob=0.10`, `style_drop_prob=0.10`, and explicit `both_drop_prob=0.05` cleanly.
6. **Optional Clean Decode Guardrails (for ablation / analysis, off or explicitly reported)**:
   - Add `decode_guardrails: bool = False` option in `sampling` (and log `lift_rate_raw` BEFORE any guardrail so we ALWAYS audit raw model pen-lift quality honestly!). When `decode_guardrails=True`: force `move=1` on the first token after a space character AND on impossible giant jumps (`||dp|| > 3.5 * median(||dp||)`). Keep `decode_guardrails=False` by default in W1–W6 so we measure true raw model performance first!

### 3. Wave 1 Configs (`configs/w1_base.yaml` .. `configs/w6_kshot_lora.yaml`)
Create Fable's exact 6-arm Wave 1 matrix (plus updated `exp_001.yaml` for MDN comparison), all using `r2_abs` (`w3` uses `r1_abs`), `uniform` $t$, `max_steps: 8000`, `batch_size: 64`, `micro_batch_size: 64` (`32` for `r1_abs`), `lr: 5e-4`, `warmup_steps: 200`, `d: 384`, `depth: 8`, `heads: 6`, `style_dim: 128`, `style_width: 256`, `bn_neck: true`, `max_ref_len: 384`, `max_seq_len: 640`, `prefix_lm_mask: true`, `static_reference: false`, `pen_mode: joint_fm`, `lambda_p: 3.0`, `writer_id_loss_weight: 0.5`, `supcon_loss_weight: 0.2`, `moment_loss_weight: 0.3`, `cfg_sweep: [[1.5, 1.0], [1.5, 2.0], [1.5, 3.0]]`, `nfe: 40, solver: euler`:
- `configs/w1_base.yaml`: Full base **F** (`r2_abs`, joint FM pen, Prefix-LM attention, BNNeck+ArcFace+SupCon+Moments).
- `configs/w2_clean_bce.yaml`: Delta from W1 -> `pen_mode: clean_bce`, `pen_threshold: 0.09` (tests Joint FM pen vs $t^2$-weighted clean BCE).
- `configs/w3_r1_abs.yaml`: Delta from W1 -> `representation: r1_abs`, `max_ref_len: 384`, `max_seq_len: 896`, `micro_batch_size: 32` (tests R2 vs R1 apples-to-apples!).
- `configs/w4_static_ref.yaml`: Delta from W1 -> `static_reference: true`, `prefix_lm_mask: false` (tests joint Prefix-LM attention vs static shallow cross-attention!).
- `configs/w5_synth_pretrain.yaml`: Delta from W1 -> `pretrain_synthetic_steps: 2000`, `max_steps: 8000` (2k synth pretrain + 6k BRUSH finetune).
- `configs/w6_kshot_lora.yaml`: `extends: w1_base.yaml`, `sweep_k: [1, 3, 5, 10, 25]`, `tta_steps: 100` (evaluates K-shot ICL vs LoRA-4 across K=1..25; ALSO add `--init-checkpoint` support to `run_experiment.py` + `modal_runner.py` so W6 can evaluate directly on W1's trained checkpoint on `/vol/runs/w1_base/checkpoints/w1_base/model.pt` in ~2 minutes without retraining from scratch!!).

### 4. Metrics & Kill-Rule Logging (`scripts/run_experiment.py` & `src/handwriting/eval/suite.py`)
- Add `lift_rate_gen` (mean pen-lift/move fraction of generated samples in R1 space AND raw R2 `lift_rate_raw` when R2) to evaluated metrics JSON!
- Support `--init-checkpoint <path>` + `--eval-only` in `run_experiment.py` (and passthrough in `modal_runner.py`) so post-hoc sweeps (like W6 K-shot ICL vs LoRA-4, or Dual CFG sweeps, or test-split final eval) can reuse any saved checkpoint on Modal Volume `/vol` in 1–2 minutes!
- Add optional `--kill-step 2000 --min-style-top1 0.85` sanity guard to `run_experiment.py` (off by default, configurable in YAML or CLI) so we immediately catch any style-encoder regression!

### 5. Unit Tests (`tests/test_wave1_fixes.py`)
- Test `FactorizedStyleEncoder` with `bn_neck=True`, ArcFace logits, margin warmup, SupCon loss finiteness & gradient flow, and batch-size-1 eval invariance.
- Test `StrokeFlowIC` with `pen_mode="joint_fm"` (exact `{-1, +1}` targets, zero noise, decode `> 0`) AND `pen_mode="clean_bce"` ($t^2$ weight, clean $t=1$ decode at $\tau=0.09$).
- Test Prefix-LM attention mask strictly prevents reference tokens from attending to noisy target tokens (perturbing `x_t` target tokens produces **EXACT ZERO** change in reference hidden representations across all DiT blocks!).
- Smoke test all 6 Wave 1 configs (`w1_base` .. `w6_kshot_lora`) on CPU + `--eval-only --init-checkpoint` path!

## Acceptance Gate
- `.venv/bin/pytest -q` 100% green (all existing 147 tests + all new tests, 0 failures).
- `ruff check src tests scripts` and `ruff format --check src tests scripts` 100% clean.
- Do NOT launch remote Modal jobs inside Codex — I will run `W1` first on Modal L40S, verify `style_train_top1 > 90%` and Gate 1 PASS, then fan out `W2–W6 + EXP-001` in parallel!
