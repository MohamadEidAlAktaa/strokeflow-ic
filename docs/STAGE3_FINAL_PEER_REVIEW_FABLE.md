## Verdict: Major Revision

The numerical substrate is sound. The headline framing is not. I re-derived every cell of Tables 4.1, 4.2, 4.3, 5.1, 5.2, the Section 6 BRUSH table, the Section 3 ceilings and leaderboard, and the Section 7 validation table from the raw JSONs, and all but a handful match. I also ran the test suite, and 228 tests pass. The code enforces the strict K budget, strips ground-truth text from references by construction, and uses one shared resample index for every paired bootstrap. What does not survive scrutiny is the executive summary. Three of its bolded claims are contradicted by the report's own CIs, one causal claim is confounded, and one artifact claim is false as of today. All fixes are textual or analysis-only. No Modal re-run is required.

**Numerical discrepancies and unverifiable values**

| # | Where | Report says | Evidence on disk | Sev |
|---|---|---|---|---|
| 1 | Table 4.1, Emuru Blk | K=1 `28`, K=5 `13` | Seed-42 counts. Three-seed means are 25.3 and 15.7. The K=15–50 row correctly uses the mean 17.7, so the column mixes aggregations. | P1 |
| 2 | §4.1 note | raw_mean norm `37.96` at K=1 | fresh49 value is 38.98 for all seeds. 37.96 is the Stage 3.0 bench30 number. The K=50 value 30.79 is fresh49. Two benchmarks spliced into one sentence. | P1 |
| 3 | §1.3, §6 | "BRUSH validation human oracle 5.46%" | No oracle artifact exists under `outputs/`. Phase 2 docs pair 5.46% CER with Top-1 84.1%, which those docs identify as the Test oracle. The split label is unsupported either way. | P1 |
| 4 | §9.8 | champion downloaded to `checkpoints/champion_v3/model.pt` | Only a 201 MB `model.pt.tmp` partial exists. | P1 |
| 5 | §1.1, §9.3 | official HWD win "on every seed" for K in 15, 25, 50 | `sf_v3_90m_42k5_words_summary.json` is absent. The lines summary holds 4 of 20 entries. Claim is consistent with mean ± std but cannot be verified from disk. | P1 |
| 6 | §2.2 | 60,170 cached samples | Components sum to 60,169. BRUSH train is 25,929 from `splits.json`. | P2 |
| 7 | §7 table | "(audit 6.73%)" for both 18M 20k and 45M-CVL 30k | Identical value for two different runs. No audit-time artifact on disk. | P2 |
| 8 | §7 table | 45M-CVL "30k peak", HWD 1.9141 | The 35k checkpoint has HWD 1.8673. 30k is the peak on word CER, line CER and dp_amr only. State the criterion. | P2 |
| 9 | §2.3 | audited by Codex "gpt-6.3-astra" | The audit document names no model. | P2 |
| 10 | §5.1 footnote | One-DM budget "2 words" | One-DM is a one-shot method. Cite the HWD generation protocol or drop the number. | P2 |
| 11 | §2.1 vs §7 | 3-layer text encoder vs "removing the 2-layer text encoder" | Both true. The 45M base has 2 layers, the 90M has 3. Reads as a contradiction. | P2 |
| 12 | Table 4.1 | K=5 ICL CER 30.94%, Emuru K=5 CER 132.80% | JSON gives 30.95% and 132.79%. | P2 |
| 13 | All figures | absolute paths under a `.gemini/antigravity` directory | Outside the repo. `outputs/stage3_3` has 6 of 7 figures. The BRUSH audit grid lives at `outputs/v3_90m_test_final/audit_grid.png`. | P2 |
| 14 | §8 | A100 pricing, "54 word runs" | No A100 rows. AMR and neutral pairs share one generation, so 27 generations. The ledger has no cost fields. | P2 |

**Overclaims and statistical overstatement**

- **P0. "Dominates independent HWD VGG-16 writer-ID across the entire K ≥ 5 range, climbing monotonically, surpassing Emuru."** This holds only against DiffusionPen. Emuru leads single-word Top-1 at K=5 and K=15, and writer-level Top-1 at K=5. Writer-level Top-1 dips at K=25. At K=50 the delta versus Emuru is +1.63 pts with CI [-7.69, +10.75] single-word and +10.88 pts with CI [-8.16, +29.25] writer-level. Both cross zero.
- **P0. "Beats every published SOTA ZIP on the exact same 355 lines."** Versus Emuru the HWD delta is -0.1323 with CI [-0.3664, +0.1000] and an 85% sign fraction. The BFID margin of 1.1 has no uncertainty attached. SF also uses 50 reference words against Emuru's single line. At the matched-budget rows the HWD delta versus Emuru is -0.0165 at K=5 and -0.1461 at K=15, both crossing zero. The DP and VATr++ wins do hold at matched budgets, which is the stronger thing to say.
- **P0. The word-level HWD win over DiffusionPen is conditional on the AMR renderer, and the summary never says so.** With neutral rendering SF loses to DP native5 on HWD at every K, with a K=50 proxy delta of +0.198 and CI [+0.068, +0.327]. The AMR appearance gain of 0.30 is larger than the SF-versus-DP gap of 0.12, and nib_scale was calibrated to IAM scan appearance. The writer-ID win is renderer-robust, since neutral K=50 Top-1 is 18.50% against DP's 5.31%. Lead with that.
- **P1. "Beats all DiffusionPen variants on official HWDScore from K=15 onward" has no inferential support.** The only bootstrap is the equal-image proxy, and it crosses zero against every DP variant at every K. DP's best HWD is at K=1, and SF overtakes that only at K≥15. Compute the patch-pooled per-writer HWD bootstrap for words, as the script already does for lines.
- **P1. "Scaling cleanly from K=1 to K=50."** HWD is flat from K=15 onward because the char-RAG prefix is capped at 15. Say it saturates at K≈15.
- **P1. "Improves every K ≥ 5 metric" over the 45M ablation is false.** The 45M model has higher HWD-VGG single-word Top-1 at K=5, higher writer-level Top-1 at K=5 and K=25, and higher DP-MNv2 raw Top-1 at every K ≥ 5.
- **P1. "Confirming CVL diversity directly aids unseen IAM generalization" is confounded.** The 42.5k to 50k comparison coincides with the schedule tail and is on the selection set. The direct test at 45M shows CVL hurt IAM-val, with word CER rising from 24.94% to 32.55%. The fresh49 ablation changes scale and CVL together. Attribute the gain jointly.
- **P1. "Capacity-per-writer stability threshold" rests on four runs with differing step counts and schedules.** The drift forensics outputs are not archived. Present it as a hypothesis.
- **P1. "Below the human oracle" on BRUSH.** The oracle is the HTR's own error on real strokes. Beating it means generations are more HTR-legible than real handwriting, the same pattern as IAM stripped CER landing below real. Frame as reaching the metric floor. Also state whether the 300 v3 queries are a subset of the 400 v2 queries, since the 3× claim is unpaired.
- **P1. Single-seed K=15 iam_lines result in the executive summary.** Its HWD of 1.8193 sits below the three-seed K=50 mean. Label it single-seed or move it out of the headline.
- **P2.** BFID is compared without any uncertainty throughout. Seventy paired comparisons across seven metrics carry no multiplicity note. Emuru's local word CER of 120% is 2.3× its official iam_words CER, and that gap needs one sentence of explanation.

**Methodological points not yet in the report**

- TrOCR-base-handwritten is itself IAM-fine-tuned, scores 29.2% CER on real IAM words, and 322 of 490 targets are ≤4 characters where real CER is 42%. The CER metric is dominated by short tokens. Add the length-stratified CER that is already in the JSON.
- Whether InkSight-Small-p's training data overlaps IAM test writers is not stated. One sentence settles it.
- The matched-subset analysis omits HWD, so "leaves all conclusions unchanged" covers CER and writer-ID only.
- HWD on 490 words or 355 lines is not comparable to full-set leaderboard values. The report never cross-compares, but should say why.

**Prioritized fixes**

P0, required before any SOTA claim:
1. Rewrite executive-summary bullet 2 to claim writer-ID dominance over DiffusionPen only, drop "monotonically", and report the Emuru delta with its CI.
2. Rewrite executive-summary bullet on iam_lines to "beats DiffusionPen, VATr++ and One-DM at matched or lower reference budgets; ties Emuru on HWD and halves its CER".
3. Add one sentence to bullet 1 stating that the word-HWD advantage over DiffusionPen requires AMR rendering, and that writer-ID is the renderer-robust win.

P1, required for publication:
4. Compute and report the patch-pooled per-writer HWD bootstrap for fresh49 words, then restate the DP comparison with its CI.
5. Fix the Emuru blank counts to three-seed means and the K=1 norm to 38.98.
6. Source the 5.46% oracle to an artifact, fix the split label, and reword "below the human oracle".
7. Archive the 90M per-seed words summary and the full lines summary in `outputs/stage3_3`, or state they live only on Modal.
8. Correct the checkpoint claim once the download completes, with size and hash.
9. Replace "every K ≥ 5 metric" with the exact list, and soften the CVL and capacity-threshold causal language.
10. Label the K=15 iam_lines row as single-seed wherever it appears outside Table 5.1.

P2, polish:
11. Fix 60,170 to 60,169, the two rounding cells, the duplicated 6.73% audit values, the 30k-peak criterion, the One-DM budget, the Codex model attribution, the text-encoder layer note, the figure paths, and the budget table header.
12. Add BFID bootstrap CIs on lines, a multiplicity sentence, the length-stratified CER, the Emuru word-protocol explanation, and the InkSight training-data statement.
