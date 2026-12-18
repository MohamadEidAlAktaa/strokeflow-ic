# Phase 3 SOTA Report: Sample-Efficient Stroke-Based Handwriting Generation (`StrokeFlow-IC v3-Large`)

**Status:** Stage 3.3 complete; revised following independent read-only adversarial reviews by Fable (`docs/STAGE3_FINAL_PEER_REVIEW_FABLE.md`) and Codex (`docs/STAGE3_FINAL_PEER_REVIEW_CODEX.md`).  
**Provenance:** The champion checkpoint (`v3_large_90m_cvl`, step `42,500` EMA) and hyperparameters were selected strictly using validation results (IAM-val, IAM-train, BRUSH-val). `configs/v3_90m_test_final.yaml` was committed at `df06b04` prior to launching Stage 3.3 StrokeFlow-IC evaluations, and the written lock rationale was committed at `f9e0a8e` (`docs/STAGE3_3_CHAMPION_LOCK.md`). Baseline and ceiling caches predated `df06b04`; `experiments/ledger.jsonl` records provenance `ed81b67` for the BRUSH test entry; `iam_lines` used 1 seed (`42`) at `K ∈ {5, 15}` and 3 seeds (`{42, 100, 2026}`) at `K = 50`; and neutral-renderer paired line bootstrap analyses were added subsequently at `c833cc9`.

---

## 1. Executive Summary

1. **Controlled `fresh49` Unseen IAM-Test Word Scaling (`49` writers × `10` words = `490` targets, `3` seeds `{42, 100, 2026}`, strict image-only reference pipeline with zero GT transcript leakage):**
   - **Official `HWDScore` & renderer dependence:** `StrokeFlow-IC v3-Large` with Appearance-Matched Rendering (`AMR`, `nib_scale = 0.72` calibrated on IAM-train) achieves lower mean official `HWDScore` than every evaluated `DiffusionPen` variant (`native5`, `fixed5`, `raw_mean`, `norm_rescaled`) and `Emuru` at **`K ∈ {15, 25, 50}`** (holding across all 3 individual seeds: `1.8397 ± 0.0193` at `K=15`, `1.8399 ± 0.0294` at `K=25`, **`1.8384 ± 0.0236` ICL** / **`1.8332 ± 0.0343` LoRA** at `K=50`, plateauing from `K ≈ 15` where the char-RAG prefix caps at `15` words; vs. `DiffusionPen native5` `1.9629 ± 0.0064`, `norm_rescaled` `1.9937`, `raw_mean` `2.0291`, and `Emuru` `2.1947 ± 0.0180`). At `K = 1` and `K = 5`, `DiffusionPen` leads official `HWDScore` (`1.9027` and `1.9497–1.9737` vs. `2.3457` and `2.0007`). **Crucially, the word-level HWD advantage over `DiffusionPen` requires the AMR renderer:** under neutral rendering, `StrokeFlow-IC` trails `DiffusionPen native5` at every $K$ (`K=50` proxy `Δ = +0.1980 [+0.0683, +0.3267]`), because AMR's `-0.30` appearance gain on scanned IAM words exceeds the `0.12` `SF-IC` vs. `DiffusionPen` official HWD margin.
   - **Statistical inference on `fresh49` words:** Against `Emuru`, `StrokeFlow-IC (AMR)` is strictly favored in 1,000/1,000 paired writer-cluster bootstrap draws on both `writer_hwd_img_proxy` (`K=50` `Δ = -0.4119 [-0.6027, -0.2280]`) and TrOCR CER (`Δ = -90.32 pp [-130.76, -59.94]`, `0` blanks vs. `17.67` blanks/seed). Against all four `DiffusionPen` variants at `K ∈ {15, 25, 50}`, paired bootstrap CIs on the equal-image `writer_hwd_img_proxy` and raw CER all cross zero (`83.8%–97.1%` negative draws on proxy HWD; e.g., `K=50` vs. `native5` `[-0.2276, +0.0733]`), so word-level proxy-HWD and overall raw-CER differences against `DiffusionPen` remain **statistically inconclusive**.
   - **Renderer-robust writer-ID dominance over `DiffusionPen`:** On independent 10,400-font `HWD VGG-16` 49-way writer identification (raw-pixel gallery), `StrokeFlow-IC v3-Large` decisively beats every `DiffusionPen` variant across **`K ∈ {1, 5, 15, 25, 50}`** with zero negative draws observed at `K ≥ 5`: at `K = 50` ICL (`AMR`), **`25.51% [18.8%, 32.2%]`** single-word and **`45.58% [32.6%, 57.8%]`** 10-word pooled writer-level vs. `DiffusionPen native5` `5.31%` (`Δ = +20.20 pp [+13.47, +26.74]`) and `5.44%` (`Δ = +40.14 pp [+25.17, +53.74]`). This writer-ID win is **renderer-robust**: even `neutral` `K=50` achieves `18.50%` single-word / `27.89%` pooled (`Δ = +13.20 pp [+6.19, +20.34]` / `+22.45 pp [+10.20, +35.37]` vs. `DP native5`). Against `Emuru`, `Emuru` leads single-word Top-1 at `K=5` (`26.33%` vs. `20.20%`) and `K=15` (`23.88%` vs. `23.61%`) and pooled Top-1 at `K=5` (`37.41%` vs. `29.93%`); `SF-IC` pooled Top-1 is non-monotonic (`41.50% → 36.73% → 45.58%`), and both `K=50` deltas vs. `Emuru` cross zero (`+1.63 pp [-7.69, +10.75]` single-word; `+10.88 pp [-8.16, +29.25]` pooled).
   - **Legibility & word-length stratification:** Overall TrOCR word CER for `StrokeFlow-IC (AMR)` is numerically close to real IAM scans (`29.20%` raw / `22.72%` stripped): `28.84%` (`-0.36 pp`, stripped `19.76%`) at `K=15` and `30.26%` (`+1.06 pp`, stripped `20.24%`) at `K=50`, with `0` blank/failed prompts across all `1,470` generations per $K$. Stratifying by word length reveals that `322/490` targets are `≤ 4` chars (where even real scans incur `42.27%` TrOCR CER), whereas on multi-character words `StrokeFlow-IC` is `8.5–10.1 pp` more legible than `DiffusionPen native5` (`5–8` chars, `n=141`: `20.27–21.50%` vs. `29.98%`; `≥ 9` chars, `n=27`: `14.36–16.10%` vs. `24.47%`).

2. **Official `aimagelab/HWD` `iam_lines` (`355` reference/gallery line-ID-disjoint real un-stretched lines across `49` unseen writers, exact patch-weighted `writer_hwd_patch`):**
   - **Neutral word-composition (`K = 50`, `3` seeds):** Achieves the lowest observed official HWD (**`1.8331 ± 0.0047`**, `95% CI [1.6642, 2.0347]`) and BFID (**`32.24`**, no uncertainty computed) among all evaluated outputs, with **`11.54% [10.00%, 13.06%]`** TrOCR CER (`+1.27 pp` above real `10.27%`, `0` blanks, `0` splits). Single-seed `K = 15` (`s=42`) achieves `HWD = 1.8193, BFID = 31.95, CER = 11.83%`.
   - **Paired bootstrap vs. published SOTA ZIPs** *(caveat: published ZIPs use uncontrolled protocol-specific reference budgets, not matched to our `K` pools)*:
     - **Beats `DiffusionPen` (`2.3491 / 33.42 / 13.61%`), `VATr++` (`2.4941 / 62.96 / 6.68%`), and `One-DM` (`2.9281 / 58.21 / 24.40%`) on patch-weighted HWD** with 1,000/1,000 negative bootstrap draws at `K = 5`, `K = 15` (single-seed), and `K = 50` (3-seed: `ΔHWD = -0.5160 [-0.6663, -0.3501]`, `-0.6611 [-0.8525, -0.4746]`, and `-1.0950 [-1.2302, -0.9487]`), and beats `DiffusionPen` (`-2.07 pp [-3.39, -1.00]`) and `One-DM` (`-12.86 pp [-14.77, -11.05]`) on CER (`VATr++` retains lower CER by `4.86 pp [3.82, 5.91]`).
     - **Ties/edges `Emuru` (`1.9654 / 33.34 / 21.54%`) on HWD (statistically inconclusive) while cutting `Emuru`'s CER nearly in half:** `K = 50` `ΔHWD = -0.1323 [-0.3664, +0.1000]` (`85.0%` negative draws; `K=5` `-0.0165 [-0.2631, +0.2202]`; `K=15` `-0.1461 [-0.3900, +0.0926]`), `ΔCER = -10.00 pp [-14.87, -6.08]` (`100.0%` negative draws).
   - **Word-composition with `AMR 0.72` (`K = 50`, `3` seeds):** `HWD = 1.9552 ± 0.0113`, `BFID = 36.26`, `CER = 13.14%` — still beats `DiffusionPen`, `VATr++`, and `One-DM` on HWD (`100.0%` negative draws) and `Emuru` on CER (`-8.40 pp [-13.48, -4.41]`), while `Emuru` HWD (`-0.0102 [-0.2019, +0.1921]`) and `DiffusionPen` CER (`-0.47 pp [-2.09, +1.02]`) are inconclusive. Direct line synthesis (`direct_neutral`, `122/355` chunk splits at 44 chars) scores `HWD = 2.2692` (`patch = 2.2691`), `BFID = 42.45`, `CER = 19.75%`.

3. **Frozen BRUSH 20-Writer Online-Stroke Test (`v3_90m_test_final`, `n = 300` queries vs. Phase 2 `v2` `n = 400`):**
   - Headline `K = 5` LoRA CER is **`4.42% [2.99%, 6.40%]`** (`54.67%` Top-1, `0.4516` cos), compared with `14.20%` (`47.75%` Top-1, `0.3963` cos) across `400` Phase 2 `v2` queries (ratios range from **`2.71×` to `3.70×`** lower CER across the 10 `K × mode` arms; `3.21×` at `K=5` LoRA), reaching the real-stroke HTR recognizer's error floor (`checkpoints/eval/metrics.json`: test `5.46%` on `n=800`, val `5.44%` on `n=600`, unmatched query sets). Note `v3` evaluates the first `15` of `v2`'s `20` targets per writer with different LoRA settings and token budgets (`1024` vs. `384`), so cross-version comparisons remain unmatched aggregates.

4. **Ablations & Observational Diagnostics:**
   - **Joint scale + CVL ablation (`sf_v3_90m_42k5` vs. `sf_v3_45m_iam_40k` on `fresh49`):** The 88M IAM+CVL model improves official HWD, BFID, and TrOCR CER point estimates over the 44M IAM-only model at every `K ≥ 5` (e.g., `K=15`: HWD `1.9124 → 1.8397`, CER `31.71% → 28.84%`; `K=50`: HWD `1.8755 → 1.8384`, BFID `33.69 → 30.92`, CER `31.98% → 30.26%`), while `45M` edges `90M` on `dp_raw` Top-1 at every `K ≥ 5`, `HWD VGG-16` at `K = 5`, and pooled `HWD VGG-16` at `K = 25`. Because model scale, CVL inclusion, step count, learning rate, microbatch size, and `train_k_max` vary jointly (and `45M + CVL` hurt IAM-val CER), the gain is attributed jointly rather than to CVL alone.
   - **Late-training drift association:** Across four Stage 3.2 runs (with differing step counts and schedules), the two runs with lower parameter-to-writer ratios (`18.9M / 423w = 44.7k`, `43.8M / 702w = 62.4k`) degraded sharply in late training (`18M` by `30k–40k`, `45M+CVL` at `35k–40k`), whereas `43.8M / 423w` (`103.5k`) and `88.0M / 702w` (`125.3k`) did not. This is reported as an observational hypothesis requiring controlled replication.

---

## 2. System Design, Training Corpus & Evaluation Protocol

### 2.1 Architecture (`StrokeFlow-IC v3-Large`)
Built on Phase 2's chord-frame absolute stroke representation (`r2_abs`, `w_bar = 0.8699`, `joint_fm` pen-state flow matching with auxiliary clean-pen BCE loss, segment-reset RoPE, Dual CFG), Stage 3.2 scaled the flow-matching DiT + factorized style encoder to **`87,960,654` parameters** ([configs/v3_large_90m_cvl.yaml](../configs/v3_large_90m_cvl.yaml)):
- Backbone: `d = 640`, `depth = 16`, `heads = 10`, `max_ref_len = 1024`, `max_seq_len = 1536`, `static_reference = true` (`prefix_lm_mask = false`).
- Text & multi-word conditioning: `3`-layer bidirectional text encoder (`text_encoder_layers = 3`; the 45M base config uses `2` layers) + `word_boundary_embed = true`, `boundary_jitter = 0.08`, `train_k ∈ [1, 20]`. Vocabulary consists of the `86` BRUSH training characters plus `2` reserved tokens (Latin-script trained vocabulary; Unicode tokenization is architectural, not multilingual training).
- Style encoder: `style_width = 320`, `style_dim = 160` (`FactorizedStyleEncoder` pooling all available reference words up to `K = 50`, while char-RAG prefix attention selects up to `max_refs = 15` words within `1024` tokens). **The real-writer ArcFace classifier was enabled across all `v3` runs** (`scripts/run_experiment.py:684–690, 776–779`; `style_encoder.py:62–75`; `num_train_writers = 702`, configured angular margin `0.25`, `500`-step warmup); only synthetic pretraining (`pretrain_synthetic_steps = 0`) was disabled.
- Training & checkpointing: `50,000` steps (`batch_size = 64`, `micro_batch_size = 32`, `lr = 2.5e-4`, `warmup = 1500`, `ema_decay = 0.999`, `derender_noise_prob = 0.25` input-only jitter/split augmentation, `corpus_weights = [2.2, 1.2, 0.7]` for BRUSH/IAM/CVL, `finetune_only_primary_frac = 0.15` dropping CVL after step `42,500`). Resumed runs passed `--save-every 2500` (overriding the YAML default `save_every: 5000`), saving the locked step `42,500` EMA checkpoint (`model_step_042500.pt`).
- Locked inference settings ([docs/STAGE3_3_CHAMPION_LOCK.md](STAGE3_3_CHAMPION_LOCK.md)): `Euler 40 NFE`, Dual CFG `(1.5, 2.5)` on IAM and `(2.0, 2.5)` on BRUSH, `max_refs = 15`, `nib_scale = 0.72` (IAM-train calibrated), Anchored LoRA (`qkv,proj`, `rank = 8`, `100` steps, `lr = 1.5e-4`, `anchor = 0.5`, prior weight `0.05 / len(lora_pool)`). Exact CLI invocations (overriding script defaults `ref_kv,proj` / `lr = 3e-4` and BRUSH `--split val`) are archived in [docs/STAGE3_REPRODUCIBILITY.md](STAGE3_REPRODUCIBILITY.md).

### 2.2 Multi-Corpus Real-Writer Training Set (`702` Writers, `60,169` Cached Samples)
1. **BRUSH (`r2_abs`):** `135` online-stroke train writers (`25,929` phrases, `w_bar = 0.8699`).
2. **IAM-train (`iam_r2_abs`, `outputs/stage3_1/cache_build_summary.json`):** `24,510` offline words derendered via `InkSight-Small-p` (`93.26%` deployable geometry yield, `91.12%` strict 3px yield), typographic canonicalizer (`IAM_TYPOGRAPHIC_SPANS`, `p02/p98`), TrOCR-filtered (`≤ 0.40` CER, exempting sufficiently short stripped transcripts) → **`288` train writers** (`14,829` words + `3,730` stitched multi-word lines, `space_gap = 1.05`, `max_chars = 44`, `0` form overlap vs. `test_word_IAM.pt`). The IAM validation cache holds `37` unfiltered writers (`35` in the validation manifest, capped at `34` across Stage 3.2 sweeps: `338` words, `125` stitched lines; the early Stage 3.1 gate used `340` words and `123` lines). *Validation-vs-test difference:* IAM-val uses GT-conditioned cached InkSight references, reference-derived galleries, and stitched lines, whereas `fresh49` uses strictly image-only TrOCR-conditioned references, disjoint galleries, and real official lines.
3. **CVL-train (`cvl_r2_abs`, `outputs/stage3_1b/cache_build_summary.json`):** `20,686` English-only (`text_id ∈ {1, 2, 4, 7, 8}`) words derendered (`90.33%` deployable geometry yield), TrOCR-filtered (`≤ 0.40`, with short-string exemption) → **`279` surviving train writers** (`12,551` words + `3,130` stitched lines), drawn from the full CVL pool after reserving `30` original CVL testset writers as held-out. Total cached training samples: `25,929 + 14,829 + 3,730 + 12,551 + 3,130 = 60,169`.

### 2.3 Zero-Leakage Confirmatory Benchmark (`fresh49` & Official `aimagelab/HWD` `iam_lines`)
- **Dataset construction (`outputs/stage3_3/fresh50_prep_summary.json`):** `49` completely untouched IAM-test writers (`0` overlap with retired `bench30`, `0` form overlap with IAM-train across all `173` forms; directory path `/vol/data/iam/fresh50/` retains the initial target name while `49` writers qualified with `≥ 70` words). Hashes: writer-list `0371076c...`, full ordered word manifest `8be3fff5...`, line-inclusive manifest `024444da...`. Each writer has three strictly disjoint word partitions: `50` references (`2,450`), `10` gallery words (`490`), and `10` targets (`490`).
- **Strict image-only test-time parity:** Reference words NEVER use ground-truth transcripts: `TrOCR-base-handwritten(ref_img) → InkSight-Small-p(ref_img, trocr_text) → smooth → typographic canonicalizer → OnlineCTCHTR CTC alignment against trocr_text` (`0` blank TrOCR outputs, `21.43%` stripped ref TrOCR CER, `0` OOV chars stripped, `2,449/2,450` CTC aligned). All `74/2,450` (`3.0%`) InkSight stalls were recovered strictly within-image via Otsu/dark-percentile skeletonization (hard-capped `≤ 400` points; distinct from the initial derenderer's empty-output fallback), yielding `2,450/2,450` valid ICL/style references, `0` out-of-budget peeks, and `0` failed prompts. **LoRA pool note:** The `74` skeleton-fallback references are excluded from the LoRA adaptation pool (`scripts/modal_stage3_3_sf.py:291–308`), so LoRA prior scaling uses `0.05 / len(lora_pool)` (`0` writers had empty LoRA pools, `lora_skipped_writers = 0`).
- **Official `iam_lines` (`355` lines across `49` writers):** Selected from `aimagelab/HWD` `iam_lines__reference.zip` by matching `fresh49` writers and excluding every line stem present in `fresh49` reference and gallery partitions (**line-ID disjoint**; form-level disjointness is not enforced and selected lines may share forms or words with `fresh49` word targets).
- **Pre-launch script audit ([docs/STAGE3_3_SCRIPT_AUDIT.md](STAGE3_3_SCRIPT_AUDIT.md)):** Independently audited before Stage 3.3 execution (`2cb666f`), enforcing within-budget `K=1` recovery, ordered sample/line assertions, truncated SHA-256 `run_fingerprint` cache validation (with checkpoint identity by path/size/mtime), single-producer manifest-bound `galleries.pt`, exact `writer_hwd_patch` for lines, and observed point estimates with `boot_frac_lt_0`. One visual-grid caveat remains: the `DiffusionPen` and `Emuru` showcase tiles in `fig_p3_fresh49_words.png` were regenerated under the same `K=50` protocol using separate random-draw sequences rather than loaded from the scored cache.

---

## 3. Stage 3.0 Context & `fresh49` Oracle Ceilings

- **Official full-IAM `aimagelab/HWD` leaderboards (`outputs/stage3_0/official_hwd_leaderboard.json`):**
  - `iam_lines` (`n = 2,925`): GT `CER 7.73%`; `Emuru` `HWD 1.8736 / BFID 18.24 / CER 22.64%`; `DiffusionPen` `2.1347 / 16.77 / 11.50%`; `VATr++` `2.3822 / 41.65 / 4.88%`; `One-DM` `2.8303 / 42.22 / 21.16%`.
  - `iam_words` (`n = 17,729`): GT `CER 32.29%`; `DiffusionPen` `1.7750 / 9.20 / 27.69%`; `One-DM` `2.2771 / 10.57 / 23.74%`; `Emuru` `3.0251 / 52.37 / 52.67%`.
  - *Sample-size note:* `HWDScore` depends on sample count per writer and writer composition, so full-IAM leaderboard HWD values (`17,729` words / `2,925` lines) are **not directly comparable** to `fresh49` (`490` words / `355` lines).
- **Stage 3.0 reconstruction floors (separate experiments, not a shared paired set):** On official `iam_words` ZIPs, VAE autoencoding floors were `Emuru VAE 0.6438`, `SD3-Medium VAE 0.8446`, `DiffusionPen VAE 0.9165`. Separately, on `391` retained IAM-train calibration words (`nib_scale = 0.72`), our 0-parameter AMR achieved `1.0807` (`orig_xy`) and `1.1763` (`tight_pad2`).
- **`fresh49` oracle ceilings (`outputs/stage3_3/ceilings_and_lines.json`, `490` targets; `real_ink_*` has `17/490` InkSight stalls):**

| Ceiling (`fresh49` words) | Blk | Official HWD ↓ | Img Proxy ↓ | BFID ↓ | Raw CER ↓ | Strip CER ↓ | `HWD VGG-16` Raw 1-w / w-T1 ↑ | `DP-MNv2` Raw 1-w / w-T1 ↑ | `DP-MNv2` AMR 1-w / w-T1 ↑ (diag.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real_raw` (real scans) | `0` | `0.0000` | `0.0000` | `-0.99`\* | `29.20%` | `22.72%` | `45.51% / 91.84%` | `82.65% / 95.92%` | `33.06% / 44.90%` |
| `real_ink_amr072` (oracle ink + AMR) | `17` | `1.1010` | `0.9617` | `22.89` | `29.83%` | `22.67%` | `34.49% / 67.35%` | `14.90% / 24.49%` | `36.12% / 69.39%` |
| `real_ink_neutral` (oracle ink, neutral) | `17` | `1.9856` | `1.8856` | `73.35` | `46.42%` | `36.37%` | `19.39% / 32.65%` | `6.53% / 6.12%` | `5.92% / 8.16%` |

*Notes:* (\*) `real_raw` self-comparison yields `BFID = -0.9944` due to numerical covariance/sqrtm behavior in `fid_score_crop64x64`, so small BFID differences (`~1` point) should be treated cautiously. Reconstructing real words via `InkSight + AMR 0.72` preserves stripped CER (`22.72% → 22.67%`) while `DP-MNv2` Raw Top-1 drops `82.65% → 14.90%` (recovering to `36.12%` on the diagnostic oracle-GT AMR gallery); this demonstrates strong sensitivity of `DP-MNv2` to the combined derendering/rendering transform (without isolating scanner texture alone). Note also that `HWD VGG-16` writer-ID shares its pretrained 10,400-font VGG-16 backbone with `HWDScore`, providing correlated rather than wholly orthogonal evidence.

---

## 4. Stage 3.3 Confirmatory Results: `fresh49` Unseen IAM-Test Words (`K = 1..50`)

All statistics below are verified directly against `outputs/stage3_3/stage3_3_analysis.json`, `sf_v3_90m_42k5_words_summary.json` (`54` entries), `sf_v3_45m_iam_40k_words_summary.json` (`30` entries), `diffusionpen_summary.json`, and `emuru_summary.json`. Bootstrap intervals are **unadjusted 95% writer-cluster percentile bootstrap CIs** (`1,000` resamples over `49` writers, fixed 49-way galleries, fixed seeds `{42, 100, 2026}`, character-weighted CER).

![fresh49 Unseen IAM-Test Scaling Curves](../outputs/stage3_3/fig_p3_k_scaling_curves.png)

*Figure 1 note:* Panel (a) shows official `HWDScore` 3-seed `mean ± std`; Panels (b–d) show pooled observed point estimates with 95% writer-cluster bootstrap CIs.

### 4.1 Selected Scaling Configurations (`K = 1, 5, 15, 25, 50` Words — 3-Seed Means & Pooled Bootstrap Points)

*(Shows primary `SF-IC` arms, `45M -CVL` ablation, and all `DiffusionPen` and `Emuru` baselines; all 53 evaluated word configurations are archived in `outputs/stage3_3/stage3_3_analysis.json`.)*

| Model / Variant | $K$ | Eff. $K$ | Official HWD ↓ (mean ± std) | Img Proxy ↓ `[95% CI]` | BFID ↓ | Raw CER ↓ `[95% CI]` | Strip CER ↓ | `HWD VGG-16` 1-w T1 ↑ `[95% CI]` | `HWD VGG-16` w-T1 ↑ `[95% CI]` | `DP-MNv2` Raw T1 ↑ | Blk/seed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SF-IC v3-90M ICL (AMR)`** | `1` | `1.0 / 1.0` | `2.3457 ± 0.0217` | `2.1530 [1.994, 2.310]` | `29.65` | `43.11% [37.73, 49.57]` | `35.70%` | `15.03% [9.4, 21.4]` | `19.73% [10.2, 29.9]` | `12.11%` | `0.00` |
| **`SF-IC v3-90M ICL (AMR)`** | `5` | `5.0 / 5.0` | `2.0007 ± 0.0049` | `1.8712 [1.725, 2.034]` | `30.63` | `30.95% [27.45, 35.23]` | `22.11%` | `20.20% [13.5, 26.8]` | `29.93% [17.7, 41.5]` | `11.63%` | `0.00` |
| **`SF-IC v3-90M ICL (AMR)`** | `15` | `15.0 / 15.0` | **`1.8397 ± 0.0193`** | **`1.6989 [1.564, 1.838]`** | `28.57` | **`28.84% [25.99, 31.89]`** | **`19.76%`** | `23.61% [17.3, 30.0]` | `41.50% [28.5, 53.7]` | `13.13%` | `0.00` |
| **`SF-IC v3-90M ICL (AMR)`** | `25` | `15.0 / 25.0` | `1.8399 ± 0.0294` | `1.7067 [1.572, 1.845]` | `29.08` | `29.85% [26.78, 33.37]` | `20.09%` | `24.08% [17.6, 30.8]` | `36.73% [24.5, 48.3]` | `13.06%` | `0.00` |
| **`SF-IC v3-90M ICL (AMR)`** | `50` | `14.9 / 50.0` | **`1.8384 ± 0.0236`** | `1.7127 [1.584, 1.852]` | `30.92` | `30.26% [26.95, 34.19]` | `20.24%` | **`25.51% [18.8, 32.2]`** | **`45.58% [32.6, 57.8]`** | `13.47%` | `0.00` |
| **`SF-IC v3-90M + LoRA (AMR)`** | `5` | `5.0 / 5.0` | `1.9976 ± 0.0073` | `1.8700 [1.723, 2.032]` | `30.51` | `31.01% [27.50, 35.31]` | `22.18%` | `20.61% [14.0, 27.4]` | `29.25% [17.7, 40.1]` | `11.50%` | `0.00` |
| **`SF-IC v3-90M + LoRA (AMR)`** | `15` | `15.0 / 15.0` | `1.8409 ± 0.0200` | `1.6989 [1.564, 1.836]` | **`28.35`** | **`28.77% [25.78, 32.23]`** | `19.98%` | `23.95% [17.5, 30.4]` | `42.86% [29.2, 55.1]` | `13.54%` | `0.00` |
| **`SF-IC v3-90M + LoRA (AMR)`** | `25` | `15.0 / 25.0` | `1.8365 ± 0.0217` | `1.7019 [1.568, 1.844]` | `28.62` | `29.36% [26.25, 33.07]` | `20.08%` | `23.95% [17.5, 30.5]` | `37.41% [25.2, 49.0]` | `13.20%` | `0.00` |
| **`SF-IC v3-90M + LoRA (AMR)`** | `50` | `14.9 / 50.0` | **`1.8332 ± 0.0343`** | `1.7100 [1.584, 1.846]` | `30.52` | `30.78% [27.57, 34.79]` | `20.60%` | `25.31% [18.6, 32.0]` | `44.90% [32.0, 57.8]` | `13.61%` | `0.00` |
| `SF-IC v3-90M ICL (neutral)` | `50` | `14.9 / 50.0` | `2.1346 ± 0.0102` | `1.9903 [1.838, 2.158]` | `82.06` | `40.46% [37.15, 44.35]` | `28.93%` | `18.50% [11.8, 25.3]` | `27.89% [17.0, 40.1]` | `5.58%` | `0.00` |
| `SF-IC v3-45M -CVL ICL (AMR)` | `15` | `15.0 / 15.0` | `1.9124 ± 0.0247` | `1.7986 [1.661, 1.945]` | `31.53` | `31.71% [28.38, 35.55]` | `21.92%` | `21.36% [15.2, 28.0]` | `33.33% [21.8, 44.9]` | `13.40%` | `0.00` |
| `SF-IC v3-45M -CVL ICL (AMR)` | `50` | `14.9 / 50.0` | `1.8755 ± 0.0204` | `1.7815 [1.650, 1.925]` | `33.69` | `31.98% [28.86, 35.60]` | `22.33%` | `23.20% [17.3, 29.4]` | `40.14% [27.2, 52.4]` | `14.49%` | `0.00` |
| `DiffusionPen (native5)` | `1` | `1.0` | `1.9027 ± 0.0024` | `1.7592 [1.621, 1.904]` | `31.49` | `34.31% [30.77, 37.68]` | `21.90%` | `8.71% [6.0, 12.0]` | `10.88% [4.1, 19.1]` | `25.03%` | `0.00` |
| `DiffusionPen (native5)` | `5` | `5.0` | `1.9737 ± 0.0065` | `1.8098 [1.673, 1.947]` | `33.55` | `30.47% [27.61, 33.54]` | `19.55%` | `4.63% [3.1, 6.4]` | `4.08% [0.7, 8.8]` | `10.68%` | `0.00` |
| `DiffusionPen (native5)` | `15` | `5.0` | `1.9697 ± 0.0207` | `1.8064 [1.672, 1.947]` | `33.38` | `31.35% [28.61, 34.39]` | `19.91%` | `4.49% [3.3, 5.9]` | `4.08% [0.7, 8.2]` | `11.36%` | `0.00` |
| `DiffusionPen (native5)` | `50` | `5.0` | `1.9629 ± 0.0064` | `1.7923 [1.663, 1.930]` | `32.40` | `30.01% [27.06, 33.27]` | `18.93%` | `5.31% [3.7, 7.1]` | `5.44% [1.4, 10.9]` | `12.52%` | `0.00` |
| `DiffusionPen (fixed5)` | `50` | `5.0` | `1.9737 ± 0.0065` | `1.8098 [1.673, 1.947]` | `33.55` | `30.47% [27.61, 33.54]` | `19.55%` | `4.63% [3.1, 6.4]` | `4.08% [0.7, 8.8]` | `10.68%` | `0.00` |
| `DiffusionPen (raw_mean)` | `50` | `50.0` | `2.0291 ± 0.0051` | `1.8558 [1.725, 1.992]` | `34.31` | `30.67% [27.70, 33.58]` | `19.93%` | `3.67% [2.4, 5.0]` | `1.36% [0.0, 3.4]` | `9.05%` | `0.00` |
| `DiffusionPen (norm_rescaled)` | `50` | `50.0` | `1.9937 ± 0.0074` | `1.8267 [1.700, 1.964]` | `33.29` | `30.57% [27.49, 33.82]` | `18.94%` | `4.69% [3.1, 6.4]` | `4.08% [0.7, 8.2]` | `11.29%` | `0.00` |
| `Emuru` (1024px strip) | `1` | `1.0` | `2.5380 ± 0.0174` | `2.3562 [2.199, 2.514]` | `80.29` | `261.48% [191.3, 342.1]` | `255.74%` | `20.75% [13.8, 28.0]` | `31.29% [19.7, 43.5]` | `4.76%` | `25.33` |
| `Emuru` (1024px strip) | `5` | `4.86` | `2.2295 ± 0.0085` | `2.1666 [1.977, 2.355]` | `62.13` | `132.79% [93.7, 178.9]` | `126.07%` | `26.33% [19.2, 34.0]` | `37.41% [25.2, 50.3]` | `14.63%` | `15.67` |
| `Emuru` (1024px strip) | `15–50` | `5.98` | `2.1947 ± 0.0180` | `2.1246 [1.939, 2.320]` | `55.47` | `120.58% [89.6, 161.9]` | `112.04%` | `23.88% [16.8, 31.5]` | `34.69% [21.1, 48.3]` | `13.74%` | `17.67` |

*Notes:* Raw and Stripped CER columns report pooled bootstrap observed points matching the displayed CIs. `Eff. K` for `StrokeFlow-IC` lists `prefix_refs / style_pool_refs` (LoRA additionally excludes the `74/2,450` skeleton fallbacks). `DiffusionPen` `raw_mean` norm shrinks on `fresh49` from **`38.98`** (`K=1`) to `30.79` (`K=50`); `norm_rescaled` restores norm `39.98` yet still degrades HWD from `1.9497` (`K=5`) to `1.9937` (`K=50`). `Emuru`'s `1024 px` strip saturates at `eff. K = 5.98` (`K = 15, 25, 50` share cached runs; `K = 1` blanks `[28, 23, 25]`, `K = 5` `[13, 19, 15]`, `K = 15–50` `[17, 17, 19]`). `Emuru`'s higher word CER on `fresh49` (`120.58%` vs. `52.67%` on official `iam_words`) reflects autoregressive blank-termination and repetition collapse on short single-word targets (`322/490` are `≤ 4` chars; see `fig_p3_fresh49_words.png`). Generation-only throughput (excluding ref processing, adaptation, rendering, and scoring) at `K=50` is `9.1 chars/s` (ICL) and `7.3 chars/s` (LoRA; adaptation `9.35 s/writer`); no formal paired ICL-vs-LoRA test was run. Note minor fp16 cached-feature rounding between original `DP norm_rescaled` summaries and reanalyzed `hwd_raw_t1` at `K=15, 25`.

**Length-stratified `fresh49` TrOCR Word CER (3-seed means):**

| Target Word Length | $n$ | `real_raw` | `real_ink_amr072` | `SF-IC v3-90M ICL K=15` | `SF-IC v3-90M ICL K=50` | `DP native5 K=50` | `Emuru K=50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `≤ 4` chars | `322` | `42.27%` | `41.61%` | `40.77%` | `43.30%` | `31.68%` | `130.13%` |
| `5–8` chars | `141` | `18.96%` | `21.04%` | **`20.27%`** | **`21.50%`** | `29.98%` | `114.30%` |
| `≥ 9` chars | `27` | `17.98%` | `18.35%` | **`16.10%`** | **`14.36%`** | `24.47%` | `108.49%` |

### 4.2 Paired Writer-Level Bootstrap Deltas (`1,000×` Draws, Observed Point Estimates)

| Comparison (`SF-IC v3-90M` − Baseline) | $K$ | $\Delta$ `Img Proxy` ↓ `[95% CI]` (`f<0`) | $\Delta$ `Raw CER` (pp) ↓ `[95% CI]` (`f<0`) | $\Delta$ `HWD VGG-16 1-w T1` (pp) ↑ `[95% CI]` (`f<0`) | $\Delta$ `HWD VGG-16 w-T1` (pp) ↑ `[95% CI]` (`f<0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ICL (AMR)` vs. `DP native5` | `15` | `-0.1076 [-0.2554, +0.0447]` (`0.912`) | `-2.52 [-5.93, +1.10]` (`0.930`) | **`+19.12 [+12.93, +25.38]`** (`0.000`) | **`+37.41 [+22.43, +50.34]`** (`0.000`) |
| `ICL (AMR)` vs. `DP native5` | `50` | `-0.0796 [-0.2276, +0.0733]` (`0.838`) | `+0.25 [-3.40, +4.14]` (`0.456`) | **`+20.20 [+13.47, +26.74]`** (`0.000`) | **`+40.14 [+25.17, +53.74]`** (`0.000`) |
| `LoRA (AMR)` vs. `DP native5` | `50` | `-0.0823 [-0.2290, +0.0679]` (`0.846`) | `+0.77 [-2.86, +4.74]` (`0.357`) | **`+20.00 [+13.40, +26.53]`** (`0.000`) | **`+39.46 [+24.49, +53.06]`** (`0.000`) |
| `ICL (AMR)` vs. `DP fixed5` | `50` | `-0.0971 [-0.2301, +0.0551]` (`0.905`) | `-0.21 [-3.87, +3.76]` (`0.533`) | **`+20.88 [+13.95, +27.55]`** (`0.000`) | **`+41.50 [+27.21, +54.42]`** (`0.000`) |
| `ICL (AMR)` vs. `DP raw_mean` | `50` | `-0.1431 [-0.2936, +0.0115]` (`0.962`) | `-0.41 [-4.05, +3.36]` (`0.586`) | **`+21.84 [+14.96, +28.64]`** (`0.000`) | **`+44.22 [+31.29, +57.14]`** (`0.000`) |
| `LoRA (AMR)` vs. `DP norm_rescaled` | `50` | `-0.1167 [-0.2666, +0.0387]` (`0.927`) | `+0.21 [-3.79, +4.11]` (`0.446`) | **`+20.61 [+13.88, +27.14]`** (`0.000`) | **`+40.82 [+26.53, +53.74]`** (`0.000`) |
| `ICL (neutral)` vs. `DP native5` | `50` | `+0.1980 [+0.0683, +0.3267]` (`0.001`) | `+10.45 [+6.19, +15.00]` (`0.000`) | **`+13.20 [+6.19, +20.34]`** (`0.000`) | **`+22.45 [+10.20, +35.37]`** (`0.000`) |
| `ICL (AMR)` vs. `Emuru` | `15` | **`-0.4257 [-0.6228, -0.2328]`** (`1.000`) | **`-91.74 [-132.3, -60.9]`** (`1.000`) | `-0.27 [-9.73, +8.98]` (`0.518`) | `+6.80 [-12.93, +25.85]` (`0.230`) |
| `ICL (AMR)` vs. `Emuru` | `50` | **`-0.4119 [-0.6027, -0.2280]`** (`1.000`) | **`-90.32 [-130.8, -59.9]`** (`1.000`) | `+1.63 [-7.69, +10.75]` (`0.348`) | `+10.88 [-8.16, +29.25]` (`0.126`) |
| `ICL (neutral)` vs. `Emuru` | `50` | `-0.1343 [-0.3446, +0.0620]` (`0.916`) | **`-80.11 [-121.4, -48.0]`** (`1.000`) | `-5.37 [-14.42, +3.74]` (`0.856`) | `-6.80 [-24.49, +11.56]` (`0.734`) |

*Statistical notes:* `f<0` is the empirical fraction of 1,000 paired writer-cluster bootstrap draws with $\Delta < 0$ (not a calibrated p-value; `f<0 = 0.000` indicates no negative draws observed and does not separately exclude exact zero ties). All 70 paired word comparisons are unadjusted for multiplicity. Word-level paired bootstrap uses equal-image-weight `writer_hwd_img_proxy` rather than patch-weighted official `HWDScore` because scored baseline word images were not retained (only image-mean `hwd_f` embeddings); official `HWDScore` differences (`-0.1245` ICL / `-0.1297` LoRA vs. `DP native5` at `K=50`, holding on every individual seed for `K ∈ {15, 25, 50}`) remain descriptive without a paired patch-pooled CI.

### 4.3 Matched-Subset Sensitivity (`473 / 490` Non-Blank `real_ink_amr072` Targets)
Excluding the `17/490` targets where `InkSight` stalled on the ceiling leaves CER and single-word writer-ID rankings unchanged (HWD, BFID, and pooled writer-ID were not recomputed on this subset): `real_raw` (`CER 28.86%`, stripped `22.30%`, `hwd_t1 44.82%`), `real_ink_amr072` (`27.19% / 19.81% / 35.73%`), `SF-IC v3-90M K=50 ICL (AMR)` (`29.91% [26.73, 33.70]`, stripped `19.77%`, `hwd_t1 25.09% [18.65, 31.44]`, `dp_raw 13.25%`), `DP native5 K=50` (`29.77% [26.79, 33.08]`, `hwd_t1 5.43% [3.88, 7.29]`, `dp_raw 12.26%`), `Emuru K=50` (`121.54% [90.07, 163.65]`, `hwd_t1 24.24% [16.88, 32.06]`).

### 4.4 Qualitative Visual Audit (`fresh49` Words & `K = 1 → 50` Progression)

![fresh49 Word Comparison Grid](../outputs/stage3_3/fig_p3_fresh49_words.png)

![K=1 to 50 Scaling Progression](../outputs/stage3_3/fig_p3_k_progression.png)

Visual inspection confirms zero visible error tiles and illustrates the error modes: `Emuru` collapses into repeating squiggles (`w3 'corner'`, `w15 'number'`) or truncated glyphs (`w4 'Senior'`); `DiffusionPen` defaults toward generic style and garbles harder cursive (`w6 'successful'`, `w15 'number'`); `StrokeFlow-IC v3` transfers each writer's slant, loop geometry, and nib weight (e.g., bold diagonal `w11 'a'`, loose cursive `w3 'corner'`, tall condensed `w15 'number'`), visibly sharpening between `K=1` and `K=15..50`. Remaining stroke-level artifacts are also visible (`w13 'but'` reads close to `bul`, `w25 'bit'` has an elongated `t` crossbar). *Note:* `DP` and `Emuru` showcase tiles were regenerated under the same `K=50` protocol using separate random-draw sequences.

---

## 5. Stage 3.3 Confirmatory Results: Official `aimagelab/HWD` `iam_lines` (`355` Lines)

On the `355` reference/gallery line-ID-disjoint lines across `49` unseen writers, exact patch-weighted `writer_hwd_patch` agrees with official `HWDScore` to four decimal places across every single-seed run and 11 of 12 aggregates (`direct_neutral K=50` official `2.2692` vs. patch aggregate `2.2691`, `0.0001` rounding difference).

![Official iam_lines Visual Comparison](../outputs/stage3_3/fig_p3_iam_lines.png)

### 5.1 Complete Line-Level Table (All 12 `StrokeFlow-IC` Aggregates + Published SOTA ZIPs)

| Model / Mode | $K$ (seeds) | Official HWD ↓ (`patch` 95% CI) | BFID ↓ | TrOCR CER ↓ `[95% CI]` | $\Delta$ CER vs. Real (pp) | Blk / Split |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Real (IAM reference)` | — | `0.0000` | `0.00` | `10.27% [8.99, 11.50]` | `0.00` | `0 / 0` |
| `Emuru` (published ZIP)\* | uncontrolled | `1.9654 [1.8010, 2.1502]` | `33.34` | `21.54% [17.77, 25.86]` | `+11.27` | `—` |
| `DiffusionPen` (published ZIP)\* | uncontrolled | `2.3491 [2.1576, 2.5505]` | `33.42` | `13.61% [12.45, 14.78]` | `+3.34` | `—` |
| `VATr++` (published ZIP)\* | uncontrolled | `2.4941 [2.3523, 2.6508]` | `62.96` | **`6.68% [5.66, 7.58]`** | `-3.59` | `—` |
| `One-DM` (published ZIP)\* | uncontrolled | `2.9281 [2.7586, 3.1128]` | `58.21` | `24.40% [21.93, 26.99]` | `+14.13` | `—` |
| **`SF-IC v3-90M (wordcomp, neutral)`** | `5` (`s=42`) | `1.9489 [1.7775, 2.1444]` | `32.53` | `13.08% [10.24, 16.85]` | `+2.81` | `0 / 0` |
| **`SF-IC v3-90M (wordcomp, neutral)`** | `15` (`s=42`, 1 seed) | `1.8193 [1.6418, 2.0240]` | `31.95` | `11.83% [9.94, 13.49]` | `+1.56` | `0 / 0` |
| **`SF-IC v3-90M (wordcomp, neutral)`** | `50` (`3 seeds`) | **`1.8331 ± 0.0047 [1.6642, 2.0347]`** | **`32.24`** | **`11.54% [10.00, 13.06]`** | **`+1.27`** | **`0 / 0`** |
| `SF-IC v3-90M (wordcomp, AMR 0.72)` | `5` (`s=42`) | `2.1397 [2.0094, 2.2854]` | `35.48` | `15.18% [11.62, 20.04]` | `+4.91` | `0 / 0` |
| `SF-IC v3-90M (wordcomp, AMR 0.72)` | `15` (`s=42`, 1 seed) | `1.9677 [1.8354, 2.1193]` | `35.13` | `13.09% [11.12, 14.87]` | `+2.82` | `0 / 0` |
| `SF-IC v3-90M (wordcomp, AMR 0.72)` | `50` (`3 seeds`) | `1.9552 ± 0.0113 [1.8334, 2.0969]` | `36.26` | `13.14% [11.28, 15.09]` | `+2.87` | `0 / 0` |
| `SF-IC v3-90M (direct, neutral)` | `5` (`s=42`) | `2.3010 [2.1331, 2.4820]` | `39.77` | `21.29% [17.78, 24.46]` | `+11.02` | `0 / 122` |
| `SF-IC v3-90M (direct, neutral)` | `15` (`s=42`, 1 seed) | `2.3067 [2.1393, 2.4826]` | `42.83` | `20.47% [17.47, 23.21]` | `+10.20` | `0 / 122` |
| `SF-IC v3-90M (direct, neutral)` | `50` (`3 seeds`) | `2.2692 ± 0.0128 [2.1054, 2.4357]` | `42.45` | `19.75% [17.33, 22.07]` | `+9.48` | `0 / 122` |
| `SF-IC v3-90M (direct, AMR 0.72)` | `5` (`s=42`) | `2.6613 [2.5028, 2.8242]` | `45.17` | `26.25% [22.46, 29.78]` | `+15.98` | `0 / 122` |
| `SF-IC v3-90M (direct, AMR 0.72)` | `15` (`s=42`, 1 seed) | `2.6790 [2.4986, 2.8541]` | `50.15` | `24.87% [21.37, 28.25]` | `+14.60` | `0 / 122` |
| `SF-IC v3-90M (direct, AMR 0.72)` | `50` (`3 seeds`) | `2.6462 ± 0.0124 [2.4859, 2.8093]` | `48.80` | `24.49% [21.76, 27.08]` | `+14.22` | `0 / 122` |

*Uncontrolled-budget caveat (`*`):* Published `aimagelab/HWD` ZIPs represent each system's published outputs on the `355` lines without matched reference budgets, reference identities, transcript access, or inference conditions. BFID values carry no bootstrap CIs. Both `neutral` and `AMR 0.72` are presented side by side; note the lock document originally framed `neutral` as an ablation and neutral paired line deltas were added post-lock in `c833cc9`.

### 5.2 Paired Writer-Level Bootstrap Deltas on `iam_lines` (`K = 50`, 3-Seed Aggregated)

| Comparison (`SF-IC v3-90M K=50` − Published Baseline) | $\Delta$ `HWD (patch)` ↓ `[95% CI]` (`f<0`) | $\Delta$ `TrOCR CER` (pp) ↓ `[95% CI]` (`f<0`) |
| :--- | :---: | :---: |
| **`wordcomp_neutral`** vs. `DiffusionPen` | **`-0.5160 [-0.6663, -0.3501]` (`1.000`)** | **`-2.07 [-3.39, -1.00]` (`1.000`)** |
| **`wordcomp_neutral`** vs. `Emuru` | `-0.1323 [-0.3664, +0.1000]` (`0.850`) | **`-10.00 [-14.87, -6.08]` (`1.000`)** |
| **`wordcomp_neutral`** vs. `VATr++` | **`-0.6611 [-0.8525, -0.4746]` (`1.000`)** | `+4.86 [+3.82, +5.91]` (`0.000`) |
| **`wordcomp_neutral`** vs. `One-DM` | **`-1.0950 [-1.2302, -0.9487]` (`1.000`)** | **`-12.86 [-14.77, -11.05]` (`1.000`)** |
| **`wordcomp_amr072`** vs. `DiffusionPen` | **`-0.3939 [-0.5739, -0.2185]` (`1.000`)** | `-0.47 [-2.09, +1.02]` (`0.737`) |
| **`wordcomp_amr072`** vs. `Emuru` | `-0.0102 [-0.2019, +0.1921]` (`0.515`) | **`-8.40 [-13.48, -4.41]` (`1.000`)** |
| **`wordcomp_amr072`** vs. `VATr++` | **`-0.5390 [-0.6971, -0.3860]` (`1.000`)** | `+6.46 [+5.09, +8.02]` (`0.000`) |
| **`wordcomp_amr072`** vs. `One-DM` | **`-0.9729 [-1.1070, -0.8353]` (`1.000`)** | **`-11.26 [-13.29, -9.33]` (`1.000`)** |

### 5.3 Renderer Reversal Between `fresh49` Words and `iam_lines`
The two IAM benchmarks exhibit opposite renderer preferences (`neutral` lowers `K=50` line HWD by `0.1221` relative to `AMR`, whereas `AMR` lowers `K=50` word HWD by `0.2962` relative to `neutral`; no paired renderer-difference CI was computed). Direct grayscale statistics (archived in `docs/STAGE3_REPRODUCIBILITY.md`) show a sharp background difference: `fresh49` word scans (`n=490`) have median `245.3`, mean `214.0`, and `43.2%` pixels `≥ 250` (`H = 64 px`), whereas `iam_lines` reference images (`n=355`) have median `254.3`, mean `237.5`, and `74.3%` pixels `≥ 250` (`H = 141.2 px`). A plausible hypothesis (supported visually in `fig_p3_iam_lines.png`) is that word-estimated gray-paper AMR introduces an off-white background box penalized against bright-white `iam_lines`, while `direct` line synthesis suffers from splitting `122/355` lines exceeding `44` characters.

---

## 6. Frozen BRUSH 20-Writer Test (`v3_90m_test_final` vs. Phase 2 `v2`)

Evaluated on the frozen 20-writer BRUSH test split (`Euler 40 NFE`, `cfg = (2.0, 2.5)`, `qkv,proj` Anchored LoRA `r=8, 100 steps, lr=1.5e-4, anchor=0.5`, `max_ref_len = 1024`, `max_targets_per_writer = 15`, `n = 300` queries). Phase 2 `champ_v2_test_final` evaluated `400` queries (`20` targets/writer — `v3` uses the first `15` of `v2`'s `20` targets per writer), `200` un-anchored LoRA steps (`lr = 1e-3`), and `max_ref_len = 384`, so cross-version comparisons are unmatched aggregates. For reference, the frozen online HTR model's own real-stroke error (`checkpoints/eval/metrics.json`) is `5.46%` on BRUSH test (`n = 800`) and `5.44%` on BRUSH val (`n = 600`), also on unmatched query sets.

![BRUSH 20-Writer Test Comparison](../outputs/stage3_3/fig_p3_brush_test.png)

| $K$ | Mode | `v2` CER ↓ (`n=400`) | **`v3-Large` CER ↓ (`n=300`, 95% CI)** | `v2` Unseen-Char CER | **`v3` Unseen-Char CER** | `v2` Top-1 ↑ | **`v3` Top-1 ↑** | `v2` Cos ↑ | **`v3` Cos ↑** | **`v3` Slant ↓** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | ICL | `18.86%` | **`5.80% [3.94, 8.21]`** | `18.82%` | **`6.83%`** | `38.75%` | **`49.00%`** | `0.3029` | **`0.3586`** | `4.47°` |
| `1` | LoRA | `21.79%` | **`5.89% [4.09, 8.23]`** | `22.03%` | **`7.14%`** | `39.00%` | **`51.67%`** | `0.3101` | **`0.3619`** | `4.46°` |
| `3` | ICL | `14.75%` | **`5.45% [3.86, 7.17]`** | `17.26%` | **`7.88%`** | `40.50%` | **`61.33%`** | `0.3542` | **`0.4439`** | `4.07°` |
| `3` | LoRA | `15.45%` | **`5.41% [3.87, 7.02]`** | `17.96%` | **`8.13%`** | `49.50%` | **`62.33%`** | `0.3837` | **`0.4481`** | `4.06°` |
| `5` | ICL | `13.11%` | **`4.48% [2.97, 6.74]`** | `17.48%` | **`6.78%`** | `39.00%` | **`56.00%`** | `0.3555` | **`0.4518`** | `4.06°` |
| `5` | LoRA | `14.20%` | **`4.42% [2.99, 6.40]`** | `18.36%` | **`7.18%`** | `47.75%` | **`54.67%`** | `0.3963` | **`0.4516`** | `4.06°` |
| `10` | ICL | `13.20%` | **`4.50% [2.98, 6.68]`** | `18.57%` | **`5.59%`** | `37.75%` | **`50.00%`** | `0.3625` | **`0.4528`** | `3.85°` |
| `10` | LoRA | `14.70%` | **`4.70% [3.13, 7.00]`** | `21.59%` | **`6.03%`** | **`53.75%`** | `50.33%` | `0.4115` | **`0.4578`** | `3.83°` |
| `25` | ICL | `13.24%` | **`4.42% [2.85, 6.87]`** | `23.96%` | **`10.84%`** | `38.50%` | **`53.00%`** | `0.3780` | **`0.4363`** | `3.57°` |
| `25` | LoRA | `14.84%` | **`4.44% [2.75, 7.02]`** | `25.44%` | **`9.24%`** | **`59.50%`** | `56.67%` | `0.4424` | **`0.4537`** | `3.53°` |

![BRUSH Test Audit Grid](../outputs/v3_90m_test_final/audit_grid.png)

*Observations:* Across the 10 arms, `v3-Large` achieves `2.71×` to `3.70×` lower overall CER than `v2` (`3.21×` at headline `K=5` LoRA, reaching the real-stroke HTR floor) and raises 0-shot ICL Top-1 by `+10.25` to `+20.83 pp` and cosine by `+0.0557` to `+0.0963`. At `K = 10..25`, `v2`'s stronger un-anchored LoRA (`200` steps, `lr = 1e-3`) achieved slightly higher Top-1 (`59.50%` vs. `56.67%` at `K=25`) at the cost of `+1.60 pp` CER drift, whereas `v3`'s anchored LoRA preserved CER (`4.42% → 4.44%`) and maintained higher cosine (`0.4537` vs. `0.4424`) and lower slant error (`3.53°` vs. `3.63°`). *Unseen-character note:* `cer_unseen` counts character positions whose characters do not appear in the writer's reference pool; at `K = 25`, support drops to only `249` characters (`v3`) and `338` characters (`v2`), limiting interpretation of the `K = 25` uptick.

---

## 7. Stage 3.2 Ablations & Observational Stability Analysis

![Stage 3.2 Scaling, Stability, and Ablations](../outputs/stage3_3/fig_p3_ablations.png)

| Run (`configs/*.yaml`) | Params (`p/w`) | Writers | Checkpoint (Criterion) | IAM-Val `K=25` HWD ↓ | IAM-Val Word CER (strip) ↓ | IAM-Val Line CER ↓ | IAM-Val `dp_amr` / `se_w` ↑ | BRUSH-Val CER / Top-1 (`n=225, cfg 2.0, 2.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3_ablation_18m_iam` (`cfg 2.0, 2.5`) | `18.92M` (`44.7k`) | `423` | `20k` (best IAM-val) | `1.9300` | `29.65% (19.01%)` | `29.10%` | `48.2% / 73.5%` | *(6-query audit `6.73%`)* |
| `v3_ablation_18m_iam` (`cfg 2.0, 2.5`) | `18.92M` (`44.7k`) | `423` | `40k` final † | `2.1634` | `75.60% (63.44%)` | `41.77%` | `38.8% / 32.4%` | `34.00% / 34.22%` † |
| `v3_ablation_no_textenc` (`cfg 2.0, 2.5`) | `43.72M` (`103.4k`) | `423` | `20k` | `1.8762` | `25.30% (15.56%)` | `26.82%` | `47.6% / 67.7%` | `11.52% / 44.89%` *(20k)* |
| `v3_main_45m_iam_40k` (`cfg 2.0, 2.5`) | `43.77M` (`103.5k`) | `423` | `20k` (matched) | `1.9262` | `24.46% (15.44%)` | `27.68%` | `49.1% / 70.6%` | *(6-query audit `11.54%`)* |
| `v3_main_45m_iam_40k` (`cfg 2.0, 2.5`) | `43.77M` (`103.5k`) | `423` | `40k` | `1.9154` | `24.76% (16.28%)` | `19.56%` | `47.6% / 58.8%` | `6.57% / 63.56%` *(40k)* |
| `v3_main_45m_iam_40k` (`cfg 1.5, 2.5`) | `43.77M` (`103.5k`) | `423` | `40k` | `1.8439` | `24.94% (16.83%)` | `18.71%` | `48.2% / 61.8%` | — |
| `v3_main_45m_cvl` (`cfg 1.5, 2.5`) | `43.80M` (`62.4k`) | `702` | `30k` (best word/line CER & `dp_amr`) | `1.9141` | `32.55% (23.00%)` | `18.74%` | `51.2% / 70.6%` | *(6-query audit `6.73%`)* |
| `v3_main_45m_cvl` (`cfg 1.5, 2.5`) | `43.80M` (`62.4k`) | `702` | `35k` (best HWD) | `1.8673` | `34.66% (24.82%)` | `21.61%` | `48.5% / 73.5%` | *(6-query audit `5.77%`)* |
| `v3_main_45m_cvl` (`cfg 1.5, 2.5`) | `43.80M` (`62.4k`) | `702` | `50k` final † | `1.9654` | `53.62% (42.01%)` | `34.11%` | `45.0% / 52.9%` | `18.83% / 46.67%` † |
| **`v3_large_90m_cvl` (`cfg 1.5, 2.5`)** | **`87.96M` (`125.3k`)** | **`702`** | **`42.5k` ★** | **`1.8237`** | **`24.82% (16.04%)`** | **`14.05%`** | **`52.4% / 73.5%`** | **`5.25% / 64.00%`** |
| `v3_large_90m_cvl` (`cfg 1.5, 2.5`) | `87.96M` (`125.3k`) | `702` | `50k` (post CVL-off) | `1.8652` | `26.15% (17.68%)` | `15.74%` | `50.3% / 73.5%` | `5.30% / 67.11%` |

- **Observational late-training drift (`†`):** Across the four runs (which also differ in total steps, schedules, and learning rates), `18m_iam` (`44.7k params/writer`) degraded by `30k` (`37.32%` IAM-val CER) to `75.60%` at `40k`, and `45m_cvl` (`62.4k params/writer`) rose from `34.66%` (`35k`) to `61.23%` (`40k`). Weight-diff diagnostics archived in `docs/STAGE3_REPRODUCIBILITY.md` showed larger late relative shifts in `time_embed`/`modulate`/`blocks.0–1.qkv` (`0.14–0.20`) without BatchNorm divergence. Because only four runs exist without controlled schedule parity, a capacity-per-writer threshold remains an empirical hypothesis rather than an established causal law.
- **Text encoder & word-boundary embedding (`v3_ablation_no_textenc`):** Removing the 2-layer text encoder and word-boundary embedding from the 45M architecture degraded matched-step `20k` IAM-val `K=5` `dp_amr` (`38.8%` vs. `43.2%`), `se_w` (`52.9%` vs. `64.7%`), and `K=25` word CER (`25.30%` vs. `24.46%`), while yielding lower `K=25` HWD (`1.8762` vs. `1.9262`) and line CER (`26.82%` vs. `27.68%`). On BRUSH-val, `no_textenc` (`20k`) scored `11.52%` CER / `44.89%` Top-1, which is not step-matched to `45M IAM`'s `40k` BRUSH-val (`6.57%` / `63.56%`).
- **Joint scale + CVL effect (`sf_v3_90m_42k5` vs. `sf_v3_45m_iam_40k`):** On `fresh49`, `90M` improves official HWD, BFID, and CER point estimates over `45M` at every `K ≥ 5` (`K=15` `-0.0727` HWD / `-2.87 pp` CER; `K=50` `-0.0371` HWD / `-2.77` BFID / `-1.72 pp` CER), while `45M` has slightly better `K=1` HWD (`2.3240` vs. `2.3457`), higher `dp_raw` Top-1 at every `K ≥ 5`, higher `HWD VGG-16` at `K=5`, and higher pooled `HWD VGG-16` at `K=25`. On IAM-val, adding CVL at `45M` degraded word CER (`24.94% → 32.55%`), and the `90M` `42.5k → 50k` CVL-off drop (`1.8237 → 1.8652` HWD, `14.05% → 15.74%` line CER, `se_w` unchanged at `73.53%`) lacked a continued-CVL control — hence `fresh49` gains are attributed jointly to model scale, CVL diversity, and recipe changes.
- **LoRA & `max_refs` trade-offs:** On `45M` IAM-val at `cfg = (2.0, 2.5)`, `anchor = 0.5` reduced `ref_kv,proj` LoRA line-CER drift `3.1×` vs. `anchor = 0.0` (`+0.50` vs. `+1.56 pp`). At `cfg = (1.5, 2.5)`, `45M` `ref_kv,proj` edged `qkv,proj` on HWD (`1.8640` vs. `1.8690`) and identity (`53.55% / 82.35%` vs. `52.96% / 76.47%`) while trailing on word/line CER (`27.90% / 19.23%` vs. `26.03% / 18.15%`); on `90M 50k`, `qkv,proj` (`lr = 1.5e-4`) beat `ref_kv,proj` on HWD (`1.8595` vs. `1.8613`), `dp_amr` (`55.62%` vs. `51.48%`), and `se_w` (`82.35%` vs. `76.47%`), whereas `ref_kv,proj` had lower line CER (`14.09%` vs. `15.87%`). On `90M 37.5k`, `max_refs = 15` beat `max_refs = 20` on word CER (`24.21%` vs. `24.40%`), line CER (`14.52%` vs. `15.01%`), and `dp_amr` (`51.18%` vs. `48.52%`), while `max_refs = 20` had slightly lower HWD (`1.8329` vs. `1.8383`).

---

## 8. Reconstructed Phase 3 Compute Ledger (Unverified Against Modal Billing)

The table below reconstructs GPU-hours from recorded local JSON timers and Modal app logs (`docs/STAGE3_REPRODUCIBILITY.md`). **Actual billed Modal expenditure and compliance with the `\$70–\$80` target cap remain unverified pending Modal provider invoice reconciliation.**

| Stage | Work Completed (Recorded Counts) | Reconstructed L40S GPU-Hours | Est. Cost @ `\$1.95/hr` (Unverified) |
| :--- | :--- | :---: | :---: |
| Stage 3.0 | Official `aimagelab/HWD` leaderboards, VAE/AMR sanity checks, `bench30` baselines, audit fixes | `~4.50` *(est.)* | `~\$8.78` |
| Stage 3.1a & 3.1b | IAM derendering (`3.960` hr), CVL derendering (`3.493` hr), cache builds & gate (`0.664` hr) | **`8.12`** *(recorded)* | `~\$15.83` |
| Stage 3.2 | 5 training runs (`18.738` hr recorded net) + `36` non-gate IAM-val dirs (`2.832` hr recorded) | **`21.57`** *(recorded; excl. `~1.0` hr lost preemptions)* | `~\$42.06` |
| Stage 3.3 Baselines | `fresh49` prep + derendering, ceilings, `iam_lines` baselines, `DP` (39 unique + 21 aliased), `Emuru` (9 unique + 6 aliased) | `~2.10` *(est.)* | `~\$4.10` |
| Stage 3.3 Confirmatory | `sf_v3_90m_42k5` words (`27` shared configs / `54` scored entries, `~3.8` hr), `iam_lines` (`5` shared configs / `20` entries, `~1.8` hr), `45M` ablation (`15` shared configs, `0.74` hr), BRUSH Test (`0.46` hr), `--mode analyze` (`0.24` hr) | `~7.05` *(est. + recorded)* | `~\$13.75` |
| **Reconstructed Total** | **All Stages 3.0–3.3 (before preemption loss / container overhead)** | **`~43.34` GPU-hr** | **`~\$84.51` (unverified)** |

---

## 9. Local Verification, End-to-End Inference & Limitations

- **Local verification:** All `228` unit tests pass (`.venv/bin/pytest -q`). The bit-exact EMA-only inference export (`model_step_042500_ema.pt`) is archived on Modal and CRC-verified locally at `checkpoints/champion_v3/model.pt` (`351,945,269` bytes, `SHA-256: 31d8de018ca5ce53690ed6bc038145e3b1a712b6075bf8e0b17128a6068d5963`). End-to-end local inference via `scripts/synthesize_from_sample.py` (`--device cpu`, `16 s`, zero adaptation) on the GoodNotes PDF sample (`outputs/e2e_demo/writer162_goodnotes.pdf`) ran cleanly (output saved to `outputs/e2e_demo/v3_champ_pdf_writer162/comparison.png`). *Pipeline note:* `synthesize_from_sample.py` uses direct PDF/photo ingestion and un-anchored LoRA options, which differ from the `InkSight + TrOCR` IAM benchmark pipeline.

![End-to-End GoodNotes PDF Inference (v3-Large, 0-shot ICL, CPU)](../outputs/e2e_demo/v3_champ_pdf_writer162/comparison.png)

- **Key Limitations & Caveats:**
  1. **Renderer dependence of word HWD & inconclusive proxy CIs vs. `DiffusionPen`:** Word-level official HWD superiority over `DiffusionPen` requires `AMR` (`nib_scale = 0.72` calibrated on IAM-train); neutral rendering loses to `DP` on HWD while retaining a strong writer-ID advantage. All 24 `SF-IC (AMR)` vs. `DP` paired `writer_hwd_img_proxy` and raw-CER CIs cross zero; patch-pooled word HWD bootstrap could not be computed because scored baseline word images were not cached.
  2. **Uncontrolled published ZIP budgets & inconclusive `Emuru` HWD on `iam_lines`:** Published `aimagelab/HWD` baseline ZIPs do not equalize reference budgets or inference setups; neutral `wordcomp` `K=50` beats `DiffusionPen`, `VATr++`, and `One-DM` on patch-weighted HWD (`100%` negative draws) and halves `Emuru`'s CER, while `ΔHWD` vs. `Emuru` crosses zero (`[-0.3664, +0.1000]`) and BFID lacks CIs.
  3. **TrOCR recognizer & short-word skew:** `TrOCR-base-handwritten` is IAM-fine-tuned and incurs `29.20%` raw CER on real `fresh49` words (`42.27%` on the `322/490` targets `≤ 4` chars).
  4. **Pretrained derenderer provenance:** `InkSight-Small-p` is an off-the-shelf Google Research model; whether any IAM test writer appeared in its upstream pretraining data cannot be independently verified.
  5. **Skeleton fallbacks & LoRA pool:** `74/2,450` (`3.0%`) `fresh49` reference words required within-image skeleton fallback and were excluded from the LoRA adaptation pool.
  6. **Unadjusted multiple comparisons:** The `70` paired word deltas and `128` paired line deltas report unadjusted 95% writer-cluster percentile bootstrap CIs over fixed galleries and 3 fixed seeds.
  7. **Direct full-line chunking, BRUSH query mismatch & Latin-only vocabulary:** Direct synthesis splits `122/355` lines `> 44` chars and trails `wordcomp`; BRUSH `v3` (`n=300`) and `v2` (`n=400`) are unmatched query aggregates; current trained vocabulary covers the `86` BRUSH Latin characters (+ `2` reserved tokens), so Arabic/multilingual extension requires retraining.
  8. **Unverified billing:** Reconstructed GPU-hours (`~43.34` hr / `~\$84.51` at assumed L40S rate) exceed the initial `\$80` target estimate and require Modal invoice verification.

---

## 10. Key Repository Files

- Configs: [v3_large_90m_cvl.yaml](../configs/v3_large_90m_cvl.yaml), [v3_90m_test_final.yaml](../configs/v3_90m_test_final.yaml)
- Protocol & Reproducibility: [STAGE3_3_CHAMPION_LOCK.md](STAGE3_3_CHAMPION_LOCK.md), [STAGE3_REPRODUCIBILITY.md](STAGE3_REPRODUCIBILITY.md)
- Audits & Peer Reviews: [STAGE3_3_SCRIPT_AUDIT.md](STAGE3_3_SCRIPT_AUDIT.md), [STAGE3_FINAL_PEER_REVIEW_FABLE.md](STAGE3_FINAL_PEER_REVIEW_FABLE.md), [STAGE3_FINAL_PEER_REVIEW_CODEX.md](STAGE3_FINAL_PEER_REVIEW_CODEX.md)
- Evaluation & Inference Scripts: [modal_stage3_3_sf.py](../scripts/modal_stage3_3_sf.py), [synthesize_from_sample.py](../scripts/synthesize_from_sample.py)
- Experiment Ledger: [ledger.jsonl](../experiments/ledger.jsonl)
- Local Stage 3.3 Summaries (gitignored): `outputs/stage3_3/stage3_3_analysis.json`, `outputs/stage3_3/sf_v3_90m_42k5_words_summary.json` (`54` entries), `outputs/stage3_3/sf_v3_90m_42k5_lines_summary.json` (`20` entries), `outputs/stage3_3/sf_v3_45m_iam_40k_words_summary.json` (`30` entries)
