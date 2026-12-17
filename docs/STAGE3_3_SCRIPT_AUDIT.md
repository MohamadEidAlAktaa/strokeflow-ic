## Audit verdict — HOLD before confirmatory evaluation

**2 P0, 6 P1, 3 P2 findings.** I inspected the implementation and verified all 83 existing Modal evaluation caches against their manifests. No files were modified.

### P0 — Must fix before running

| Finding | Evidence and required fix |
|---|---|
| **K=1 reference-budget violation, reproduced** | `sf.py:408–416, 672–676`. Of 74 stalled references, skeleton recovery succeeded for only 23. Writer 83’s first reference (`9406`) produces an empty mask, causing substitution with reference `9413` outside K=1, while AMR still uses `9406`. Recover ink strictly within the original K or record an explicit failed generation. |
| **Bootstrap HWD differs from official HWD** | `bench.py:145–162, 311–319`, `sf.py:781–787, 941–944, 1105–1125`. The implementation averages image embeddings equally. Official HWD pools patch features per writer, weighting wider images more heavily. The cached AMR ceiling confirms **1.1010 official vs 0.9617 proxy**. Cache patch sums and counts before generation, or explicitly designate the bootstrap metric as a separate proxy. [Official backbone](https://github.com/aimagelab/HWD/blob/main/hwd/metrics/backbones.py) · [Official distance](https://github.com/aimagelab/HWD/blob/main/hwd/metrics/distances.py) |

### P1 — Should fix

| Finding | Evidence and action |
|---|---|
| **Incomplete seed pairing** | `sf.py:904–909, 1114–1144, 1453`. Missing word seeds are silently accepted. Line results are bootstrapped separately per seed, with only seed 42 by default. Require identical seed sets across paired word variants and aggregate line seeds within writers. |
| **Cache integrity and ordering** | `sf.py:357–362, 653–657, 877–884`. Cache hits ignore checkpoint identity, CFG, LoRA settings, manifest order and gallery writer order. Fingerprint the complete configuration and validate ordered IDs, counts and feature rows. The existing manifest hash covers writer IDs only. |
| **Latent baseline line misalignment** | `bench.py:469–475, 493`. Missing ZIP images are skipped, then predictions are assigned to a truncated prefix of the original manifest. Fail immediately on missing or ambiguous entries. Current caches passed verification. |
| **Shared gallery race** | `sf.py:368–373, 875–884`. Seed-specific temporary names still converge on one shared `galleries.pt`. Precompute once or designate one producer. Bind the gallery to its manifest and nib scale. |
| **Silent generation failures** | `sf.py:245–258, 671–694`. Empty segments disappear during concatenation. All-empty geometry renders a dot marked nonblank, reproduced locally. Line LoRA can silently revert to ICL. Preserve failed prompts, record blank flags and report effective K and adaptation skips. |
| **Unfair comparison and showcase** | `sf.py:1254–1321, 1406`, `bench.py:656–714`. Emuru averages **5.98 effective references** at K≥15. Native DiffusionPen uses five. Published line ZIPs have uncontrolled reference budgets. Showcase regeneration changes random draws and can substitute white images on exceptions. Report effective budgets, separate published-protocol comparisons and save actual scored samples. |

### P2 — Minor

- **Statistics** — `sf.py:990–995, 1039–1047, 1062–1065`. Use observed estimates for point values. `p_lt_0` is a bootstrap sign fraction, not a calibrated p-value. Matched-subset CER and identification are correctly filtered, but HWD remains full-set internally and subset CIs are discarded.
- **Gallery interpretation** — `bench.py:254–266`. AMR gallery construction uses GT transcripts. It is disjoint from generation references, so this is an oracle diagnostic. Keep independent raw-gallery VGG identification primary.
- **Plot robustness** — `sf.py:1326–1359, 1387`. Default axes shapes work. Single-row grids, missing seed-42 samples and custom K lists can break or mislabel figures. Use `squeeze=False`, dynamic headers and sample availability checks.

### Verified passes

- **No GT transcript leakage found in style conditioning**, including InkSight preparation, CTC alignment, retrieval and LoRA. All 2,450 reference transcripts matched cleaned TrOCR output.
- **All 83 caches matched** ordered writer IDs, prompt IDs and transcripts. All 490 words and 355 lines were present. No reference/gallery/target line overlap.
- Both real-ink ceilings share exactly **473 valid targets across 49 writers**.
- All 355 lines round-trip through the default splitter. No empty prompts or OOV characters against the local v3 training vocabulary.
- K=50 anchored LoRA passed a 100-step CPU test using the full 45M architecture and synthetic references, with unchanged base weights. No inherent K=50 memory failure identified.

**L40S limitation:** GPU peak memory, BF16 execution and the two-hour timeout remain unverified. No GPU jobs were launched.

**Recommendation:** Resolve both P0s and cache provenance before spending GPU time. The existing baseline prompt ordering is sound.