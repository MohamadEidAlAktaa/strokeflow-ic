# Stage 3.3 Champion Lock & Pre-Registered Evaluation Protocol

**Lock provenance:** `configs/v3_90m_test_final.yaml` was committed at `df06b04` prior to launching Stage 3.3 StrokeFlow-IC runs; this written rationale was committed at `f9e0a8e` (with post-audit factual corrections applied below). Stage 3.3 baselines/ceilings predated `df06b04`; neutral-renderer paired line bootstrap deltas were subsequently added at `c833cc9`.  
**Selection policy:** Every checkpoint, guidance scale, reference cap, rendering scale, and LoRA hyperparameter below was chosen **strictly on held-out IAM-val (`34` unseen writers from the `35`-writer validation manifest, `338` words, `125` lines; oracle word CER `24.58%`, stripped `18.52%`, line CER `12.87%`, stripped `12.39%`), IAM-train (`nib_scale`), and BRUSH-val (`n=225`, `15` writers, `K=5`)** before inspecting any `StrokeFlow-IC` Stage 3.3 test output.

## 1. Locked Champion Checkpoint

- **Run:** `v3_large_90m_cvl` (`configs/v3_large_90m_cvl.yaml`, commit `ed81b67`)
- **Checkpoint:** `/vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt` (EMA weights, step `42,500 / 50,000` — the exact final step before `finetune_only_primary_frac=0.15` dropped CVL)
- **Architecture:** `StrokeFlow-IC v3-Large`, `87,960,654` parameters (`d=640`, `depth=16`, `heads=10`, `style_width=320`, `style_dim=160`, `text_encoder_layers=3`, `word_boundary_embed=true`, `static_reference=true`, `max_ref_len=1024`, `max_seq_len=1536`, `train_k ∈ [1, 20]`, `lr=2.5e-4`, `batch_size=64`)
- **Training corpus:** `702` real human writers (`135` BRUSH + `288` TrOCR-filtered IAM-train + `279` TrOCR-filtered EN-only CVL-train; `corpus_weights=[2.2, 1.2, 0.7]`, `pretrain_synthetic_steps=0`, `derender_noise_prob=0.25`) — `125.3k params/writer`.
- **Implementation note (ArcFace & checkpointing):** The real-writer ArcFace classifier (`scripts/run_experiment.py:684–690, 776–779`; `style_encoder.py:62–75`) **was enabled** across all `v3` runs (`num_train_writers=702`, configured angular margin `0.25`, `500`-step warmup); only synthetic pretraining (`pretrain_synthetic_steps=0`) was disabled. Resumed training runs passed `--save-every 2500` (overriding the YAML default `5000`), which saved step `42,500`.

## 2. Locked Hyperparameters

| Setting | IAM (`fresh49` & `iam_lines`) | BRUSH 20-Writer Test | Selection Evidence |
| :--- | :--- | :--- | :--- |
| ODE solver / NFE | `Euler`, `40` NFE | `Euler`, `40` NFE | Phase 2–3 standard |
| Dual CFG `(text, style)` | `(1.5, 2.5)` | `(2.0, 2.5)` | IAM-val 8-pt sweep + 90M check; BRUSH-val `42.5k`/`50k` (`5.30%` vs `7.54%` CER) |
| Reference cap (`max_refs`) | `15` (within `max_ref_len=1024`) | All `K ∈ {1, 3, 5, 10, 25}` (budget `1024`) | IAM-val `37.5k`: `max_refs=15` beat `20` on word CER, line CER, and `dp_amr` |
| Renderer `nib_scale` | `0.72` (AMR) + `neutral` ablation | Vector/stroke evaluation | Calibrated on IAM-train only (Stage 3.0) |
| LoRA targets | `qkv,proj` | `qkv,proj` | IAM-val `90M 50k` (`HWD 1.8595`, `dp_amr 55.62%`, `se_w 82.35%`) |
| LoRA rank / steps / lr | `rank=8`, `100` steps, `lr=1.5e-4` | `rank=8`, `100` steps, `lr=1.5e-4` | Scaled for `88M` (vs `2e-4` at `45M`) |
| LoRA regularization | `anchor=0.5`, `prior=0.05` (`1/K`) | `anchor=0.5`, `prior=0.05` (`1/K`) | IAM-val `45M`: `anchor=0.5` cut line-CER drift 3.1× vs `0.0` (`+0.50` vs `+1.56` pts) |
| Test-time ref pipeline | Image-only: `TrOCR(ref) → InkSight-Small-p → smooth → canon → CTC(TrOCR)` | Native BRUSH online strokes | Zero GT transcript leakage; blank TrOCR → `"Derender the ink."`; empty InkSight → strictly within-image Otsu/percentile skeleton fallback (≤ 400 pts) |

## 3. Selection Evidence (Validation Only)

### 3.1 `v3_large_90m_cvl` Checkpoint Curve (IAM-val `K=25, cfg=(1.5, 2.5), max_refs=15`)

| Step | HWD ↓ | Word CER ↓ | Strip CER ↓ | Line CER ↓ | Line Strip ↓ | `dp_raw` T1 ↑ | `dp_amr` T1 ↑ | `se_w` T1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `25,000` | `1.8923` | `29.65%` | `19.67%` | `17.88%` | `16.75%` | `15.98%` | `52.37%` | **`88.24%`** |
| `37,500` | `1.8383` | **`24.21%`** | **`14.83%`** | `14.52%` | `13.71%` | `15.98%` | `51.18%` | `70.59%` |
| `37,500` (`max_refs=20`) | `1.8329` | `24.40%` | `15.25%` | `15.01%` | `14.01%` | `15.68%` | `48.52%` | `70.59%` |
| `40,000` | **`1.8154`** | `28.68%` | `19.49%` | `14.48%` | `13.81%` | `15.98%` | `48.82%` | `76.47%` |
| **`42,500` (LOCKED ★)** | `1.8237` | `24.82%` | `16.04%` | **`14.05%`** | **`13.38%`** | **`16.57%`** | **`52.37%`** | `73.53%` |
| `50,000` (post CVL-off) | `1.8652` | `26.15%` | `17.68%` | `15.74%` | `15.20%` | `16.27%` | `50.30%` | `73.53%` |
| *Ref: `45M IAM 40k`* | `1.8439` | `24.94%` | `16.83%` | `18.71%` | `17.71%` | `14.79%` | `48.22%` | `61.76%` |

- `42,500` dominates `50,000` on every single IAM-val metric (`-0.0415` HWD, `-1.33` pts word CER, `-1.69` pts line CER, `+2.07` pts `dp_amr`) and dominates `45M IAM 40k` on every single metric (`-0.0202` HWD, `-4.66` pts line CER, `+4.15` pts `dp_amr`, `+11.77` pts `se_w`).
- Compared with `40,000`, `42,500` trades `+0.0083` HWD for `-3.86` pts word CER, `-0.43` pts line CER, and `+3.55` pts `dp_amr`.

### 3.2 BRUSH-val Confirmation (`n=225, K=5, Euler 40 NFE`)

| Checkpoint | CFG | CER ↓ (95% CI) | Seen / Unseen | Top-1 ↑ | Top-5 ↑ | EER ↓ | Cos ↑ | Slant Err ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` (`diag_champ_v2_euler`) | `(2.0, 2.5)` | `14.55%` `[11.25, 18.32]` | `12.54% / 21.08%` | `48.89%` | `93.78%` | `17.27%` | `0.3385` | `4.27°` |
| `v3 45M IAM 40k` | `(2.0, 2.5)` | `6.57%` `[4.78, 8.41]` | `5.24% / 10.92%` | `63.56%` | **`95.56%`** | `15.40%` | `0.4073` | `3.90°` |
| **`v3 90M CVL 42.5k` ★** | **`(2.0, 2.5)`** | **`5.25%` `[3.72, 7.03]`** | **`4.20% / 8.65%`** | `64.00%` | `90.22%` | `16.00%` | `0.3994` | `3.80°` |
| `v3 90M CVL 50k` | `(2.0, 2.5)` | `5.30%` `[3.76, 7.21]` | `4.13% / 9.08%` | **`67.11%`** | `93.78%` | `16.44%` | `0.4182` | **`3.61°`** |
| `v3 90M CVL 50k` | `(1.5, 2.5)` | `7.54%` `[5.45, 10.12]` | `6.07% / 12.32%` | `66.22%` | `92.89%` | `15.21%` | `0.4325` | `3.68°` |

### 3.3 CFG & LoRA Selection on IAM-val `K=25`

- **90M `50k` CFG:** `(1.3, 2.5)` → `HWD 1.8546, CER 30.43%, line 16.96%`; **`(1.5, 2.5)` → `HWD 1.8652, CER 26.15%, line 15.74%`**; `(1.5, 3.0)` → `HWD 1.8843, CER 29.17%, line 16.86%`.
- **90M `50k` LoRA at `cfg=(1.5, 2.5)` (`r=8, 100 steps, anchor=0.5`):**
  - **`qkv,proj` (`lr=1.5e-4`, LOCKED ★):** `HWD 1.8595` (`-0.0057` vs ICL), `CER 26.27%`, `dp_raw 16.57%`, **`dp_amr 55.62%` (`+5.32` pts)**, **`se_w 82.35%` (`+8.82` pts)**, `line 15.87%` (`+0.13` pts).
  - `ref_kv,proj` (`lr=2e-4`): `HWD 1.8613`, `CER 25.24%`, `dp_raw 16.27%`, `dp_amr 51.48%` (`+1.18` pts), `se_w 76.47%` (`+2.94` pts), `line 14.09%` (`-1.65` pts).

## 4. Planned Confirmatory Stage 3.3 Runs

1. **`sf_v3_90m_42k5` on `fresh49` words (`49` writers × `10` words = `490` targets):** `K ∈ {1, 5, 15, 25, 50}`, seeds `{42, 100, 2026}`, ICL (`K=1..50`) + LoRA (`K=5..50`), both `amr072` and `neutral`, scored alongside cached `DiffusionPen` (all 4 variants), `Emuru`, `real_raw`, `real_ink_amr072`, and `real_ink_neutral`.
2. **`sf_v3_90m_42k5` on official `aimagelab/HWD` `iam_lines` (`355` reference/gallery line-ID-disjoint lines across `49` writers):** `K ∈ {5, 15}` (seed `42`) and `K = 50` (seeds `{42, 100, 2026}` — `multi_seed_k = 50`), ICL (`direct` + `wordcomp`), both `amr072` and `neutral`, using exact patch-weighted `writer_hwd_patch` matching `HWDScore`. (Published baseline ZIPs compared with explicit uncontrolled-reference-budget caveat.)
3. **`v3_90m_test_final` on frozen BRUSH 20-writer Test (`configs/v3_90m_test_final.yaml`):** `K ∈ {1, 3, 5, 10, 25}`, `max_targets_per_writer=15`, ICL + LoRA vs Phase 2 `champ_v2_test_final`.
4. **`sf_v3_45m_iam_40k` `-CVL / -scale` test-set ablation on `fresh49` words:** `K ∈ {1, 5, 15, 25, 50}`, seeds `{42, 100, 2026}`, ICL-only, identical `cfg=(1.5, 2.5)`, `max_refs=15`, `nib_scale=0.72`.
5. **Statistical analysis (`--mode analyze`):** `1,000×` paired writer-level bootstrap 95% CIs (reporting observed point estimates and `boot_frac_lt_0`, not calibrated p-values), explicit separation of official `HWDScore` (patch-pooled) vs `writer_hwd_img_proxy` (equal-image-mean) on words, exact `writer_hwd_patch` on lines, and `473/490` `matched_subset` accounting for `17` InkSight-stalled ceiling targets.
