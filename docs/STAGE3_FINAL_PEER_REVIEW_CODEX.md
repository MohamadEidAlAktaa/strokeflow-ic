# Final adversarial audit — **HOLD**

**Verdict:** The principal experimental results are credible, and most numerical tables are accurately transcribed. The report is **not ready for publication as a confirmatory SOTA report**. Its strongest problems concern experimental provenance, budget accounting, statistical interpretation, and an incorrect description of the training implementation.

I recommend preserving the experimental results and correcting the following claims before release.

## Audit coverage

Programmatically checked the report against all requested artifacts, including 53 aggregated word configurations, 70 paired word comparisons, 128 line comparisons, 37 validation summary files, both BRUSH metrics files, the experiment ledger, frozen BRUSH manifests, source code, and Git history.

**All 181 displayed confidence intervals in the principal results tables and matched-subset section agree with the analysis JSON at displayed precision.** The underlying per-writer `.pt` caches are unavailable locally, so independently regenerating the bootstrap distributions was impossible.

No files were modified. No Modal, GPU, training, or evaluation jobs were launched.

---

## P0 — Release blockers

### P0.1 — The budget compliance claim is unsupported

**Lines 238–247.** The reported $72.45 total materially undercounts recorded work.

| Component | Reported GPU-hours | Recorded GPU-hours |
|---|---:|---:|
| IAM derendering | Included in 5.50 | 3.960 |
| CVL derendering | Included in 5.50 | 3.493 |
| Cache builds and gate training/evaluation | Included in 5.50 | 0.664 |
| **Stage 3.1 subtotal** | **5.50** | **8.117** |
| Five Stage 3.2 training runs | Included in 18.00 | 18.738 |
| Non-gate IAM validation timers | Included in 18.00 | 2.832 |
| **Stage 3.2 subtotal** | **18.00** | **21.570** |

Replacing only these two stage estimates and retaining the remaining reported estimates gives **43.34 GPU-hours ≈ $84.51** at the report's assumed L40S rate, before additional unaccounted overhead or lost preemption time.

This is a reconstructed estimate, not a verified invoice. The available evidence cannot establish compliance with the $80 cap.

Additional discrepancies:

- Line 244 claims 33 sweeps. There are 36 non-gate IAM validation summary directories.
- Line 246 counts 54 champion word results, 30 ablation results and 20 line results. These correspond to 27, 15 and five shared generation configurations respectively, because rendering modes share trajectories and timers.
- The 60 DiffusionPen records include 21 aliases. The 15 Emuru records include six aliases.
- The ledger does not substantiate all claimed GPU types, preemption losses, analysis expenses or remote billing.

**Correction:** Replace the total with “Reconstructed estimate ≈43.34 GPU-hours / $84.51 under assumed rates. Actual billed expenditure and cap compliance remain unverified.” Reconcile against provider billing before asserting compliance.

### P0.2 — The preregistration claim exceeds the Git evidence

**Lines 3, 43, 54, 142, 246–247.**

- `df06b04` committed only `configs/v3_90m_test_final.yaml`.
- The written champion protocol was committed later in `f9e0a8e`.
- The baseline and ceiling artifacts predate both commits.
- The BRUSH test ledger records evaluation provenance `ed81b67`, preceding the claimed lock commit.
- Commit `c833cc9` subsequently added neutral-renderer line bootstrap comparisons.
- The lock's §4 specifies three seeds for line evaluation. The implementation at `df06b04` restricts multiple seeds to K=50. K=5 and K=15 contain only seed 42.

The nominal full-factorial line design contains 36 renderer/mode/seed results. The actual analysis contains 20.

**Correction:** Replace line 3 with:

> Champion checkpoint and hyperparameters were selected using validation results. The BRUSH configuration was committed in `df06b04`, and the written evaluation protocol in `f9e0a8e`. Line evaluation used one seed at K=5 and K=15 and three seeds at K=50. Neutral-renderer paired line analyses were added subsequently.

Remove the blanket assertion that every run and analysis was preregistered before test access.

### P0.3 — The ArcFace implementation caveat is factually incorrect

**Line 253 and champion lock §1.**

The training code contradicts the report:

- `scripts/run_experiment.py:684–690` assigns the real writer classifier independently of synthetic pretraining.
- `:736–739` conditionally substitutes a synthetic classifier.
- `:776–779` passes `step=i` whenever the real classifier exists.
- `src/handwriting/model/style_encoder.py:62–75` constructs the classifier when `num_train_writers > 0` and warms the angular margin.
- `src/handwriting/model/dit.py:478–486` applies the supervised ArcFace logits.

The saved champion configuration specifies 702 writers, margin 0.25 and 500 warmup steps. The relevant training revision contains this same logic.

**Correction:** Delete the inactive-margin claim and proposed fix. Replace it with:

> The real-writer ArcFace classifier was enabled, with configured angular margin 0.25 and a 500-step warmup. Synthetic pretraining was disabled.

---

## P1 — Major scientific and methodological corrections

| Report lines | Finding and required correction |
|---|---|
| **11–14, 255** | Official word HWD is lower against every evaluated DP variant at K=15, 25 and 50. However, **all 24 corresponding AMR ICL/LoRA versus DP proxy-HWD CIs cross zero**, as do their raw-CER CIs. Report descriptive official HWD superiority and inconclusive paired proxy/CER differences. Remove “marginally” and distinguish the range of mean differences from individual seed differences. |
| **11, 14** | Explicitly state that DP leads at **both K=1 and K=5** on official HWD. At K=5, native5 scores 1.9737 and norm-rescaled scores 1.9497 against SF's 2.0007. The K=15→25→50 HWD progression is 1.8397→1.8399→1.8384, consistent with a plateau. |
| **12** | “Dominates … across the entire K≥5 range” is false against Emuru. At K=5, SF scores 20.20%/29.93% versus Emuru's 26.33%/37.41%. At K=15, SF single-word identification remains slightly lower. At K=50, both Emuru identification differences cross zero, at +1.63 pp [−7.69,+10.75] and +10.88 pp [−8.16,+29.25]. Restrict dominance to DP. |
| **12** | Writer-level identification is nonmonotonic, falling from 41.50% at K=15 to 36.73% at K=25 before reaching 45.58%. Only the reported ICL single-word curve rises monotonically. |
| **12, 14, 127, 255** | `boot_frac_lt_0=0` establishes zero negative draws. It does not exclude zero-valued ties. Replace “strictly positive in 100%” with “no negative draws observed” unless ties are independently counted. |
| **13** | “Matches real human word legibility” requires a paired equivalence or noninferiority analysis with a prespecified margin. TrOCR measures recognizer error. Replace with “TrOCR CER was numerically close to real scans, at −0.36 pp for K=15 and +1.06 pp for K=50.” |
| **16–23, 142–179, 256** | “Beats every published SOTA ZIP” overstates the result. SF has the lowest point-estimate HWD and BFID on the selected 355 lines. Its neutral HWD difference against Emuru is inconclusive, −0.1323 [−0.3664,+0.1000]. VATr++ has significantly lower CER by 4.86 pp [3.82,5.91]. BFID has no reported uncertainty. |
| **18–23, 166** | Remove the asserted paper-specific ZIP reference counts unless independently documented. The artifacts establish uncontrolled budgets. They cannot establish matched reference identities, budgets, transcript access or inference conditions. Remove the causal assertion that VATr++ trades away style for CER. |
| **17, 23, 181–185** | The renderer reversal is real. Neutral improves line HWD by 0.1221, whereas AMR improves word HWD by 0.2962. The lock describes neutral as an ablation. Present both renderer results equally and disclose the subsequent neutral analysis. No paired renderer-difference CI is supplied. |
| **23** | AMR versus Emuru line HWD is −0.0102 [−0.2019,+0.1921], support 51.5%. Describe it as inconclusive. AMR versus DP CER is likewise inconclusive at −0.47 pp [−2.09,+1.02]. |
| **26, 191–210, 259** | The 5.46% real-stroke oracle is mislabeled. `checkpoints/eval/metrics.json` gives **validation 5.44%, n=600**, and **test 5.46%, n=800**. Neither is matched to the 300 v3 queries. Remove “beating the human oracle.” |
| **26, 210** | CER ratios range from **2.71× to 3.70×** across the ten BRUSH arms. K=5 LoRA is 3.21×. Replace “3× across the entire curve” with the observed range. |
| **191–210, 259** | The frozen manifests show v3 uses the first 15 of v2's 20 targets per writer at each K. Cross-version results remain unmatched aggregates. Report the different target counts, LoRA steps (100 versus 200), learning rates, anchoring and reference-token budgets (1024 versus 384). A matched-query comparison is needed for confirmatory improvement claims. |
| **195, 210** | “Unseen-phrase subset” is incorrect. The metric counts **character positions whose characters are absent from the writer's references**. At K=25, support is only 249 characters for v3 and 338 for v2. Changing target sets and decreasing support limit interpretation of the apparent uptick. |
| **29, 231** | Two drifting runs cannot establish a capacity-per-writer threshold or a causal weight-rotation mechanism. The 18M run already deteriorates by 30k (37.32% word CER). The 45M CVL run rises from 34.66% at 35k to 61.23% at 40k. Replace “threshold,” “driven by,” and “zero drift” with an observational association. The cited `scratch/diag_cliff.py` and supporting weight-difference artifacts are absent. |
| **30, 233** | “Every K≥5 metric” is false. At K=5, 90M has lower single-word and pooled writer-ID than 45M (20.20%/29.93% versus 20.34%/31.29%). At K=25, pooled ID is 36.73% versus 38.78%. DP raw identification is lower at every K≥5. Restrict the claim to HWD, BFID and CER point estimates. |
| **30, 233** | CVL and model scale are confounded with training length, learning rate, architecture, reference-training range and microbatch size. The CVL-off tail lacks a continued-CVL control. `se_w` is unchanged at 73.53%. Remove causal confirmation and “every IAM-val metric.” |
| **31, 74** | The reconstruction experiment establishes sensitivity to the combined derendering/rendering transformation. It does not isolate a scanner-texture shortcut. HWD VGG-16 identification also shares a backbone with HWD and therefore provides correlated evidence. |
| **47–48** | Validation uses GT-conditioned cached InkSight references, reference-derived identification galleries and stitched line images. This differs materially from fresh49 testing. Disclose it. CVL training also includes writers from the original CVL testset after reserving 30 writers. |
| **51–53** | Line-disjointness is supported. Form-disjointness between evaluation lines and reference/gallery words is not enforced. `modal_stage3_3_bench.py:421–437` selects known forms and excludes reference/gallery **line stems**. Replace “every form/line” with “every reference and gallery line ID.” Word targets and evaluation lines can overlap. |
| **52, 111, 257** | The 74 fallback references are excluded from the LoRA adaptation pool (`sf.py:291–308`). The prior is `0.05 / len(lora_pool)`. Report adaptation-effective K separately and disclose possible adaptation skips. Distinguish the skeleton fallback from the initial derenderer's empty-output fallback. |
| **54, 138** | The prior script audit requested actual scored baseline images. `sf.py:1523–1606` regenerates DP and Emuru showcase tiles using different random-draw sequences. The grid contains no visible error tiles, but it does not establish the quality of the scored generations. Remove the blanket “all findings resolved” claim. |
| **60–65** | The VAE reconstruction figures use official `iam_words` ZIPs. AMR uses 391 retained IAM-training calibration words. These are separate reconstruction experiments, not a shared paired VAE-versus-AMR evaluation. |
| **82** | The scaling figure's overall title implies 95% CIs for official HWD. Panel A actually displays three-seed population standard deviations (`sf.py:1449–1458`). Correct the caption and figure title. |
| **130** | Matched-subset results cover CER and single-word identification at selected K values. They do not establish unchanged HWD, BFID, pooled identification or every headline conclusion. Narrow this sentence accordingly. |
| **220–226, 232** | Six-query BRUSH training audits are mixed with 225-query validation results. The 11.52% versus 6.57% text-encoder comparison also contrasts 20k with 40k. Remove the causal BRUSH attribution or supply a matched 20k validation evaluation. |
| **234** | The 3.1× anchoring result applies to `ref_kv,proj` at CFG (2.0,2.5). At CFG (1.5,2.5), 45M `ref_kv,proj` has better HWD and identification than `qkv,proj` (1.8640 versus 1.8690, 53.55% versus 52.96%, 82.35% versus 76.47%). Report the actual trade-off. `max_refs=20` also has better HWD at 37.5k (1.8329 versus 1.8383). |
| **260** | The claimed downloaded checkpoint was absent at inspection. Only `checkpoints/champion_v3/model.pt.tmp` existed. Bit-exact equality, remote archival and 228 passing tests are unverified. The pytest cache has 230 node IDs and two historical failure entries, which do not establish current test status. Remove the completion claim pending evidence. |

---

## P2 — Numerical and reproducibility corrections

### Exact numerical corrections

| Line | Current | Correction |
|---|---:|---:|
| 45 | 60,170 cached training samples | **60,169** |
| 107 | Emuru K=1 blanks 28 | **25.33 mean per seed** (28, 23, 25) |
| 108 | Emuru K=5 blanks 13 | **15.67 mean per seed** (13, 19, 15) |
| 109 | Emuru blanks 17.7 | 17.67 for consistent precision |
| 111 | DP raw-mean norm at K=1 of 37.96 | **38.98** |
| 144, 254 | Exact four-decimal agreement across every aggregate | Direct-neutral K=50 official **2.2692**, patch aggregate **2.2691** |
| 210 | ICL Top-1 gain +10 to +21 pp | +10.25 to +20.83 pp |
| 210 | ICL cosine gain +0.06 to +0.10 | +0.0557 to +0.0963 before rounding |

The sample total is independently verified as 25,929 + 14,829 + 3,730 + 12,551 + 3,130.

**Rounding consistency.** The report generally uses averages of rounded seed summaries. The bootstrap analysis separately computes observed points from pooled counts. Both are legitimate representations of the underlying estimates, but the report should use the pooled points consistently where presenting CIs.

| Line | Metric | Report | Bootstrap observed point |
|---|---|---:|---:|
| 89 | Raw CER | 30.94% | 30.95% |
| 90 | Stripped CER | 19.77% | 19.76% |
| 94 | Stripped CER | 19.97% | 19.98% |
| 99 | Stripped CER | 22.32% | 22.33% |
| 103 | Stripped CER | 18.92% | 18.93% |
| 108 | Raw CER | 132.80% | 132.79% |

### Remaining reporting gaps

- **Line 38.** Replace “factorized velocity + clean-BCE” with `joint_fm` and auxiliary clean pen BCE. The actual champion parameter count of **87,960,654** independently checks out.
- **Line 43.** The checked-in training YAML saves every 5,000 steps. The actual run saved every 2,500. Document the override required to reproduce step 42,500.
- **Lines 47–48.** The IAM cache contains 35 validation-manifest writers, with evaluation capped at 34. The gate used 340 words and 123 lines. The later sweeps used 338 and 125. Both training filters exempt sufficiently short stripped transcripts from the CER cutoff.
- **Lines 51–54.** `0371076c…` hashes only the writer list. Report the full ordered manifest hash `8be3fff5…` and line-inclusive hash `024444da…`. The run fingerprint is a truncated SHA-256 over metadata. Checkpoint identity uses path, size and modification time.
- **Line 70.** The −0.99 BFID matches the JSON. Flag this anomalous negative self-comparison and investigate estimator numerical behavior before interpreting small BFID differences.
- **Lines 80–111.** The “Full Scaling Table” omits numerous configurations. Rename it “Selected configurations” or include all 53. DP norm-rescaled single-word identification also differs slightly between original summaries and cached-feature reanalysis at K=15 and 25, consistent with half-precision feature storage.
- **Line 111.** Throughput measures generation only. Adaptation, reference processing, rendering and scoring are excluded. The saturation explanation lacks a paired ICL-versus-LoRA test.
- **Lines 115–125, 150–179.** Express CER and identification differences in percentage points. Specify writer-cluster percentile bootstrap, fixed galleries, fixed sampled seeds, character-weighted CER and unadjusted intervals across multiple comparisons.
- **Line 148.** Four available direct-synthesis rows are missing.

| Missing configuration | HWD | BFID | CER |
|---|---:|---:|---:|
| Direct neutral K=5 | 2.3010 | 39.77 | 21.29% |
| Direct neutral K=15 | 2.3067 | 42.83 | 20.47% |
| Direct AMR K=5 | 2.6613 | 45.17 | 26.25% |
| Direct AMR K=15 | 2.6790 | 50.15 | 24.87% |

- **Lines 181–185.** The pixel-distribution measurements have no locally available raw measurement artifact. Supply the measurement code and results. The causal explanations involving gray boxes, compression and DP composition remain hypotheses.
- **Lines 220, 226, 231–232.** Both 6.73% training-audit values, the quoted weight-rotation statistics and the specific spacing example lack local supporting artifacts.
- **Lines 258, 271.** The vocabulary is derived from 86 BRUSH training characters plus two reserved tokens. Unicode handling alone does not establish Arabic support. The linked inference CLI also uses a different ingestion/adaptation pipeline from the benchmark.
- **Lines 38–54, 60, 80–82, 134–146, 193–216, 266–271.** Replace machine-specific absolute paths with repository-relative links. All seven referenced figures have byte-identical workspace copies.

### Missing reproducibility bundle

The most important missing artifacts are the champion's 90M per-seed word summary, full IAM manifests, per-writer bootstrap inputs, execution arguments and immutable checkpoint hashes. The local line summary contains only four seed-100 entries, although the analysis JSON contains all 20.

The Stage 3.3 CLI defaults also differ from the lock. Its default LoRA targets are `ref_kv,proj` with learning rate `3e-4`. BRUSH defaults to validation unless the test split is explicitly supplied. Archive the actual invocation parameters.

---

## Recommended replacement headline

> On 49 unseen IAM writers, StrokeFlow-IC v3-Large achieved lower mean official word HWD than the evaluated DiffusionPen and Emuru implementations at K=15, 25 and 50. Its writer-identification improvements over DiffusionPen were supported by paired writer-bootstrap intervals. Word-level proxy-HWD and CER differences against DiffusionPen remained statistically inconclusive. On 355 selected IAM lines, neutral word composition achieved the lowest observed HWD and BFID among the evaluated outputs, with uncontrolled published reference budgets and an inconclusive HWD difference against Emuru. Frozen BRUSH K=5 LoRA CER was 4.42% [2.99%, 6.40%] across 300 queries, compared with 14.20% across 400 Phase 2 queries.

**Final recommendation:** Retain the champion and the measured results. Withhold the unconditional SOTA, human-equivalence, causal-mechanism, complete-preregistration and budget-compliance claims until corrected. The existing evidence supports a strong empirical result without those claims.