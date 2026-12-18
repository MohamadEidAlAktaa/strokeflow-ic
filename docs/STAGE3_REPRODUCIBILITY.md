# Stage 3 Reproducibility Manifest & Diagnostic Archive

This document archives the exact CLI invocations, commit provenance, manifest hashes, training-audit trajectories, weight-rotation diagnostics, image pixel statistics, and reconstructed GPU-hour timers referenced by `docs/PHASE3_SOTA_REPORT.md`.

---

## 1. Git Provenance & Manifest / Checkpoint Identities

- **Training champion commit:** `ed81b67` (`v3_large_90m_cvl`, `50,000` steps; resumed twice after preemption/disconnect with `--resume --save-every 2500`, overriding the YAML default `save_every: 5000` so step `42,500` was saved).
- **BRUSH test config commit:** `df06b04` (`configs/v3_90m_test_final.yaml`; note `experiments/ledger.jsonl` records `git_commit` from the evaluated checkpoint/runner context `ed81b67` or local repo state at submission).
- **Written champion lock commit:** `f9e0a8e` (`docs/STAGE3_3_CHAMPION_LOCK.md`; revised post-audit to fix the ArcFace note and line-seed schedule).
- **Stage 3.3 script audit & fixes:** `0f05073` → `2cb666f` (`docs/STAGE3_3_SCRIPT_AUDIT.md`); neutral-renderer paired line deltas + 45M scaling curve + neutral word-comp grid rows added in `c833cc9`.
- **Hashes & checkpoint identities:**
  - `fresh49` writer-list hash: `0371076cdd210be93f55f9ed0a525f5bf0ae0d0dd39befd3d7a69bb840abc363`
  - `fresh49` full ordered word-manifest hash: `8be3fff5356c604d9adbae325e76d67042fa95d231db719c1a3149b7131d3266`
  - `fresh49` line-inclusive manifest hash: `024444dae10c11b336d79cc6e6b1d6d00730742f709d9be68a6914f86ac97e94`
  - BRUSH frozen split hash: `7ecf490c9bda6f73b67a1d743c424af1a17faa56ac6f55d25e960cb00aaa99a2`
  - Champion checkpoint on Modal volume: `/vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt` (`size = 703,862,772` bytes, `mtime_ns = 1797537038106874482`); bit-exact EMA-only inference export `model_step_042500_ema.pt` downloaded and CRC-verified at `checkpoints/champion_v3/model.pt` (`351,945,269` bytes, `SHA-256: 31d8de018ca5ce53690ed6bc038145e3b1a712b6075bf8e0b17128a6068d5963`).
  - 45M ablation checkpoint on Modal volume: `/vol/runs/v3_main_45m_iam_40k/checkpoints/v3_main_45m_iam_40k/model.pt` (`size = 350,291,460` bytes, `mtime_ns = 1797508022454803760`).

---

## 2. Exact Stage 3.3 Confirmatory CLI Invocations

Note that `scripts/modal_stage3_3_sf.py` defaults (`--lora-targets ref_kv,proj --lora-lr 0.0003`) differ from the locked 90M configuration, and `scripts/modal_runner.py` defaults to `--split val`; every Stage 3.3 run explicitly passed the flags below:

```bash
# 1. Champion sf_v3_90m_42k5 on fresh49 words (3 L40S, seeds 42/100/2026, ICL K=1..50 + LoRA K=5..50)
caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode words --label sf_v3_90m_42k5 \
  --ckpt-path /vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt \
  --cfg-text 1.5 --cfg-style 2.5 --max-refs 15 --nib-scale 0.72 \
  --ks 1,5,15,25,50 --seeds 42,100,2026 \
  --run-lora --lora-ks 5,15,25,50 --lora-targets qkv,proj \
  --lora-rank 8 --lora-steps 100 --lora-lr 0.00015 --lora-anchor 0.5 --lora-prior 0.05

# 2. 45M -CVL / -scale ablation on fresh49 words (3 L40S, ICL-only)
caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode words --label sf_v3_45m_iam_40k \
  --ckpt-path /vol/runs/v3_main_45m_iam_40k/checkpoints/v3_main_45m_iam_40k/model.pt \
  --cfg-text 1.5 --cfg-style 2.5 --max-refs 15 --nib-scale 0.72 \
  --ks 1,5,15,25,50 --seeds 42,100,2026 --no-run-lora

# 3. Champion sf_v3_90m_42k5 on 355 official iam_lines
#    (run_sf_lines ran K=5,15,50 for seed 42; after preemption at K=50 s100, K=50 seeds 100 & 2026 ran in parallel)
caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode lines --label sf_v3_90m_42k5 \
  --ckpt-path /vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt \
  --cfg-text 1.5 --cfg-style 2.5 --max-refs 15 --nib-scale 0.72 \
  --line-ks 5,15,50 --line-seeds 42,100,2026 --no-run-lora-lines

caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode lines --label sf_v3_90m_42k5 \
  --ckpt-path /vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt \
  --cfg-text 1.5 --cfg-style 2.5 --max-refs 15 --nib-scale 0.72 \
  --line-ks 50 --line-seeds 100 --no-run-lora-lines

caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode lines --label sf_v3_90m_42k5 \
  --ckpt-path /vol/runs/v3_large_90m_cvl/checkpoints/v3_large_90m_cvl/model_step_042500.pt \
  --cfg-text 1.5 --cfg-style 2.5 --max-refs 15 --nib-scale 0.72 \
  --line-ks 50 --line-seeds 2026 --no-run-lora-lines

# 4. Frozen BRUSH 20-writer Test (n=300 queries, max_targets_per_writer=15)
MODAL_GPU=L40S caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_runner.py \
  --configs configs/v3_90m_test_final.yaml --gpu L40S --skip-sync --split test --max-targets-per-writer 15

# 5. Paired writer-level bootstrap (1,000x) and figure suite
caffeinate -i .venv/bin/python -m modal run --detach scripts/modal_stage3_3_sf.py \
  --mode analyze --sf-labels sf_v3_90m_42k5,sf_v3_45m_iam_40k \
  --champ-label sf_v3_90m_42k5 --ks 1,5,15,25,50 --seeds 42,100,2026 --n-boot 1000 --make-grids
```

---

## 3. Archived Training-Audit Trajectories (6-Writer BRUSH Quick-Audit CER, %)

Recorded directly from Modal training logs (6 fixed BRUSH validation queries evaluated periodically during training; distinct from the 225-query full BRUSH validation evaluation):

| Step | `18.9M IAM` | `43.8M IAM` | `43.8M IAM+CVL` | `88.0M IAM+CVL` |
|---:|---:|---:|---:|---:|
| `2,500` | — | `56.73` | `64.42` | `66.35` |
| `5,000` | `48.08` | `32.69` | `33.65` | `30.77` |
| `7,500` | — | `20.19` | `20.19` | `13.46` |
| `10,000` | `16.35` | `7.69` | `14.42` | `9.62` |
| `12,500` | — | `6.73` | `5.77` | `10.58` |
| `15,000` | `10.58` | `5.77` | `7.69` | `4.81` |
| `17,500` | — | `10.58` | `8.65` | `3.85` |
| `20,000` | `6.73` | `11.54` | `16.35` | `4.81` |
| `22,500` | — | `7.69` | `11.54` | `5.77` |
| `25,000` | `5.77` | `2.88` | `8.65` | `9.62` |
| `27,500` | — | `7.69` | `8.65` | `5.77` |
| `30,000` | `6.73` | `5.77` | `6.73` | `7.69` |
| `32,500` | — | `3.85` | `7.69` | `4.81` |
| `35,000` | `11.54` | `3.85` | `5.77` | `4.81` |
| `37,500` | — | `5.77` | `9.62` | `2.88` |
| `40,000` | `32.69` | `6.73` | `20.19` | `2.88` |
| `42,500` | — | — | `16.35` | `5.77` |
| `45,000` | — | — | `14.42` | `8.65` |
| `47,500` | — | — | `17.31` | `8.65` |
| `50,000` | — | — | `22.12` | `5.77` |

---

## 4. Archived Checkpoint Weight-Diff Diagnostics

Relative L2 parameter change `||W_b - W_a||_2 / ||W_a||_2` on EMA weights across late-training windows (from remote Modal checkpoint inspection):

- **`43.8M IAM+CVL` (`35k → 40k`, drifting):** `time_embed.0.weight` `0.2000` (`norm 16.356→16.250`), `modulate.weight` `0.1746` (`26.563→27.113`), `blocks.0.attn.qkv.weight` `0.1474`, `blocks.1.attn.qkv.weight` `0.1436`, `time_embed.0.bias` `0.1419`, `time_embed.2.weight` `0.1338`. BatchNorm running stats remained bounded (`pool_norm.running_var 0.380→0.376`, `emb_norm.running_var 21.437→21.527`).
- **`18.9M IAM` (`30k → 40k`, drifting):** `blocks.1.attn.qkv.weight` `0.1329`, `modulate.weight` `0.1133`, `time_embed.2.weight` `0.1114`, `time_embed.0.weight` `0.1100`.
- **`43.8M IAM` (`30k → 40k`, non-drifting):** `modulate.weight` `0.0956`, `blocks.0.attn.qkv.bias` `0.0847`, `blocks.0.attn.qkv.weight` `0.0806` (`time_embed.*` outside top 10).

---

## 5. Archived Image Grayscale Pixel Statistics (`fresh49` Words vs. `iam_lines`)

Measured across all `490` `fresh49` word target scans (`payload.pt`) and all `355` selected `iam_lines__reference.zip` line images (8-bit grayscale `0..255`, mean across images):

| Dataset | $n$ | Median | Mean | `p05` | `p95` | Fraction `≥ 250` | Mean Height (px) | Mean Width (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fresh49` target words | `490` | `245.3` | `214.0` | `74.0` | `254.0` | `0.432` | `64.0` | `134.1` |
| `aimagelab/HWD` `iam_lines` | `355` | `254.3` | `237.5` | `111.5` | `255.0` | `0.743` | `141.2` | `1696.1` |

---

## 6. Reconstructed GPU-Hour Summary (Unverified Against Modal Billing)

Timers reconstructed from local JSON summaries and Modal app logs (excluding unlogged container startup/idle overhead and lost preemption compute; actual Modal invoice reconciliation required before asserting cap compliance):

- **Stage 3.0 (leaderboard, AMR/VAE sanity, `bench30` baselines):** `~4.5` GPU-hr (estimated; not all sub-jobs logged `elapsed_s`).
- **Stage 3.1a + 3.1b (recorded timers):** IAM derendering `3.960` hr + CVL derendering `3.493` hr + cache builds & gate `0.664` hr = **`8.117` recorded GPU-hr**.
- **Stage 3.2 (recorded timers):** 5 training runs (`v3_main_45m_iam_40k` `3.402` hr, `v3_ablation_no_textenc` `1.701` hr, `v3_ablation_18m_iam` `3.013` hr, `v3_main_45m_cvl` `4.073` hr, `v3_large_90m_cvl` `6.051` hr net; `~18.74` hr incl. eval/resumes) + `36` non-gate IAM-val summary dirs (`2.832` hr) = **`21.570` recorded GPU-hr** (plus `~1.0` hr lost across two `90M` preemptions).
- **Stage 3.3 Baselines (`fresh49` prep + derendering, ceilings, `DP`, `Emuru`):** `~2.1` GPU-hr.
- **Stage 3.3 Confirmatory (`sf_v3_90m_42k5` words `27` shared configs `~3.8` hr, `iam_lines` `5` shared configs `~1.8` hr, `45M` ablation `15` shared configs `0.74` hr, BRUSH Test `0.46` hr, `--mode analyze` `0.24` hr):** `~7.05` GPU-hr.
- **Reconstructed sum:** **`~43.3` GPU-hr** (`~\$84.5` at assumed `\$1.95/hr` L40S rate, before preemption loss and provider billing reconciliation).
