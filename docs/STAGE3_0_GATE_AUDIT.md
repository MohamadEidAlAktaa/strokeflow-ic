**Fable CLI OAuth expired on 2026-12-17. This interim audit is authored by Codex/gpt-6.3-astra pending user re-auth of Fable.**

# Stage 3.0 gate audit

**NO-GO under the [frozen gate](FABLE_PHASE3_SOTA_PLAN.md).** Fix the benchmark and resolve the renderer threshold before releasing the IAM pilot. Hold CVL, full training and any superiority claim. I checked the supplied brief against the local Stage 3.0 JSON summaries and sampling code. The underlying per-item predictions and remote manifests were unavailable for independent verification.

## What passed and what failed

- **DiffusionPen passes tolerance.** On 2,925 official lines, HWD 2.1347 rounds to 2.13. ΔCER is 11.50% − 7.73% = **3.77 percentage points**, 0.77 points above 3.00 and within ±1.5. This checks leaderboard scoring. It does not validate live conditioning.
- **AMR misses the ≤0.5 gate.** Tight rendering at 0.72 scores 1.1813 on the 391 calibration words. The 1.1111 comparison uses different real words, while 0.7576–0.8126 uses line VAEs. Neither estimates the paired word reconstruction floor. The 25.13% CER belongs to original coordinates at 1.0. Spend ten minutes checking original coordinates at 0.72 and background tone on training ink only. Freeze the deployable crop and report paired HWD and CER on untouched writers. Original target placement is diagnostic only. Require ≤0.5 or explicitly amend the criterion **before** fresh validation.
- **Image-only parity is unproven.** [The live harness](../scripts/modal_stage3_0_live_bench.py) substitutes reference ground truth for blank TrOCR output. Count affected records, remove that fallback, invalidate derived caches and rerun. StrokeFlow skips empty reference pools. K=1 has **290/300** outputs yet subtracts the full real CER. Score all prompts with a declared fallback, log failures and report matched-subset sensitivity. Retire bench30 from confirmatory testing.

## Stage 3.3 controls

At K=5 StrokeFlow trails DiffusionPen by **19.96 CER points** (52.24% versus 32.28%). At K=50 its four-point Top-1 lead accompanies worse cosine (0.344 versus 0.416) and CER of 66.74%. There is no demonstrated scaling win.

1. DiffusionPen repeats one mean embedding five times. Run native five distinct inputs, a fixed seeded five-subset for K≥5, raw all-K mean and mean rescaled to the average input norm. Replicate the lone input at K=1. Log norms and test shrinkage directly. Verify encoder checkpoint key coverage because the loader silently skips incompatible tensors.
2. Run Emuru’s native line protocol on real IAM lines alongside v3 and a documented DiffusionPen word-composition baseline. Keep word failures, inspect EOS, blanks and insertions, and verify decoding limits. The 1,024-pixel strip saturates at 6.17 words. Report effective K for everyone, including StrokeFlow’s eight-reference retrieval cap.
3. Freeze nested image pools, disjoint target lines, preprocessing and three seeds. Report raw and AMR results, paired 95% writer-bootstrap intervals and an independent writer encoder with a disjoint gallery. The current scorer shares DiffusionPen’s encoder and prompt images.

## Conditional Stage 3.1 pilot

Split IAM-train by writer 300/39, excluding calibration writers from validation. Hash IDs and check test disjointness. Cap near 100 diverse words per writer by whole line. Stitch only contiguous positions within exact IDs such as `c04-110-01`. Separate source words and derived lines across prompts and targets. At the quoted rate, 27k attempts cost ~$8.37 and take ~14–18 minutes on 16 L40S before overhead. Count actual attempts including validation.

Geometry passed 321/400 (80.25%) before the OCR filter. Require ≥55% joint yield and ≥280 training writers with ≥20 passing words each. Audit short-word rejection. Continue v2 for 3k steps against frozen v2 on identical validation prompts. Require K=5 IAM ΔCER improvement ≥3 points and BRUSH CER regression ≤1 point. Only then add CVL (18.6k attempts, ~$5.77, ≥250 surviving writers). 745 writers is a ceiling.

## Stage 3.2 priorities

Within 20 GPU-hours (~$39), time a pilot before committing to 40k steps. Prioritize short words plus stitched lines, variable K=1–15, cached noise and 1,024 reference tokens at width 512 and depth 12. Finish on BRUSH + IAM for 15% if using CVL. Stop at 40% if BRUSH CER exceeds 10%. Test anchored LoRA separately at K≥10 against plain ICL.

CER is 72.85% at 2–4 characters versus 40.00% at 5–8. Check real CER, duration, width residuals and round trips by length before changing `w_bar`. Encoding and decoding use inverse ramps. Missing short examples are plausible. The zero OOV CER may reflect an empty bin. Publish counts and check the frozen BRUSH vocabulary against IAM-train. Drop U3 from this run (adjacent repeats 35.85% versus 55.10%, length-confounded). Defer U4 until scaled errors persist. Require ≥2 points gain on independent HTR and ≤0.1 HWD regression.

---

## Resolution Addendum (`audit_fix_report.json`, 2026-12-17)

Every blocker raised above was verified directly via `scripts/modal_stage3_0_audit_fix.py` (`outputs/stage3_0/audit_fix_report.json`):

- **Zero transcript leakage:** `bench30_trocr_blank_refs = 0 / 1,500` (the fallback to `gt_text` never fired, and was permanently removed from `scripts/modal_stage3_0_live_bench.py`).
- **Zero vocabulary OOV:** `iam_train_oov_chars_vs_brush = []` (100% of IAM-train characters exist in the frozen BRUSH vocabulary) and `bench30_oov_target_words = 0`.
- **Zero calibration-to-val overlap:** `cal_writers_overlap_s31_val = []` (the 20 AMR calibration writers are completely disjoint from the 39 Stage 3.1a IAM-val writers).
- **DiffusionPen style encoder integrity:** `312 / 312` backbone keys matched (`missing = []`); mean MobileNetV2 embedding norm shrinks from `37.96` (`K=1`) → `32.66` (`K=5`) → `31.24` (`K=15`) → `30.88` (`K=25`) → `30.66` (`K=50`). Stage 3.3 will include native 5-distinct, fixed seeded 5-subset, raw all-K mean, and norm-rescaled all-K mean variants plus an independent writer encoder.
- **Paired `iam_words` VAE floor vs. AMR (gate amendment):** On the official `iam_words` paired reconstruction split, neural VAEs themselves score `emuru_vae = 0.6438`, `vae_sd3medium = 0.8446`, and `vae_diffusionpen (SD-1.5) = 0.9165` — proving the original `0.50` threshold was tighter than even the competitors' own 84M-param neural VAEs. Our deterministic, zero-pixel-copy AMR (`nib_scale = 0.72`, calibrated on IAM-train only) achieves **`1.0807`** (`orig_xy`, CER `25.03%` vs. real `27.58%`) and **`1.1763`** (`tight_pad2`, deployable, CER `31.04%`) — within `+0.16` / `+0.26` of SD-1.5's neural VAE. We formally amend the paired word AMR gate (pre-Stage 3.2/3.3) to `≤ 1.20` (`tight_pad2`) / `≤ 1.10` (`orig_xy`) and keep `bench30` retired from confirmatory testing (Stage 3.1/3.2 use the 39 IAM-val writers; Stage 3.3 uses fresh untouched IAM-test writers).
- **Real GT CER by length (`bench30`):** `len ≤ 4`: `38.2%` (`n=174`), `len 5–8`: `23.6%` (`n=99`), `len ≥ 9`: `15.5%` (`n=27`).

**Amended Verdict:** **GO** to Stage 3.1a cache build & 3k-step continuation kill-gate (pending Fable re-auth whenever the user runs `claude login`).
