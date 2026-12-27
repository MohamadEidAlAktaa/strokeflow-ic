# StrokeFlow-IC: Sample-Efficient Stroke-Based Handwriting Generation

**StrokeFlow-IC (`v3-Large`, 88.0M EMA)** is a stroke-based handwriting style transfer and generation model built on chord-frame absolute cubic Bézier stroke trajectories (`r2_abs`), joint pen-state flow matching (`joint_fm`), character/ligature-coverage in-context retrieval (`char-RAG ICL`), a factorized global style encoder (`FactorizedStyleEncoder`), and optional anchored test-time writer LoRA (`adapt_writer_lora`).

Trained on `702` real writers across BRUSH, InkSight-derendered IAM-train, and InkSight-derendered CVL-train (`60,169` cached samples), it generates resolution-independent vector handwriting directly from a small sample of a writer's real notes (native GoodNotes/stylus PDF paths or offline photos).

- **Full peer-reviewed Phase 3 report:** [docs/PHASE3_SOTA_REPORT.md](docs/PHASE3_SOTA_REPORT.md)
- **Reproducibility manifest & exact CLI commands:** [docs/STAGE3_REPRODUCIBILITY.md](docs/STAGE3_REPRODUCIBILITY.md)
- **Independent adversarial reviews:** [Fable](docs/STAGE3_FINAL_PEER_REVIEW_FABLE.md) · [Codex](docs/STAGE3_FINAL_PEER_REVIEW_CODEX.md)
- **Architecture & experiment ledger:** [docs/](docs/) · [experiments/ledger.jsonl](experiments/ledger.jsonl)

![fresh49 Unseen IAM-Test Scaling Curves](docs/figures/fig_p3_k_scaling_curves.png)

## Headline Results (`StrokeFlow-IC v3-Large`, Step 42.5k EMA)

| Benchmark | Metric | `StrokeFlow-IC v3-Large` | Key Baselines |
| :--- | :--- | :--- | :--- |
| **Official `aimagelab/HWD` `iam_lines`** (`355` unseen lines, `49` writers, `K=50` neutral word-comp, 3 seeds) | Official HWD ↓ / BFID ↓ / TrOCR CER ↓ | **`1.8331 ± 0.0047`** / **`32.24`** / **`11.54%`** (`0` blanks, `0` splits) | `Emuru` `1.9654 / 33.34 / 21.54%` · `DiffusionPen` `2.3491 / 33.42 / 13.61%` · `VATr++` `2.4941 / 62.96 / 6.68%` · `One-DM` `2.9281 / 58.21 / 24.40%` |
| **Controlled `fresh49` unseen IAM-test words** (`49` writers × `10` words, image-only refs, `K=50`, 3 seeds) | Official HWD ↓ (AMR-0.72) / `HWD VGG-16` 49-way Writer Top-1 ↑ (1-w / 10-w pooled) | **`1.8384 ± 0.0236`** ICL (`1.8332` LoRA) / **`25.51%`** / **`45.58%`** | `DiffusionPen native5` `1.9629` / `5.31%` / `5.44%` · `Emuru` `2.1947` / `23.88%` / `34.69%` |
| **Frozen BRUSH 20-writer online-stroke test** (`K=5` LoRA, `n=300`) | OnlineHTR CER ↓ / Writer Top-1 ↑ | **`4.42%`** `[2.99%, 6.40%]` / **`54.67%`** | Real-stroke HTR test floor: `5.46%` CER |

*(Note: on `fresh49` words, the official HWD margin over `DiffusionPen` requires Appearance-Matched Rendering (`AMR-0.72`) and equal-image proxy HWD bootstrap CIs cross zero, whereas `HWD VGG-16` writer-ID dominance over `DiffusionPen` holds under both AMR and neutral rendering. See [docs/PHASE3_SOTA_REPORT.md](docs/PHASE3_SOTA_REPORT.md) for all paired writer-cluster bootstrap CIs and caveats.)*

![Official iam_lines Visual Comparison](docs/figures/fig_p3_iam_lines.png)

---

## Run locally

With the dependencies from `pyproject.toml` installed in the local environment, run

```sh
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/pytest -q
.venv/bin/python -m handwriting.repr.benchmark
```

## Encode a sample

```python
from handwriting.data.synthetic import SyntheticWriterGenerator
from handwriting.repr.metrics import reconstruction_metrics
from handwriting.repr.r1_arclength import encode_r1, decode_r1
from handwriting.repr.r2_bezier import encode_r2, decode_r2

writer = SyntheticWriterGenerator(seed=42, join_mode="partial")
sample = writer.generate("A quick sketch.")
seq, char_ids = encode_r1(sample)
tokens = encode_r2(sample)
for decoded in (decode_r1(seq), decode_r2(tokens)):
    print(reconstruction_metrics(sample, decoded))
```

Reuse the writer for new samples in the same style. The built-in registry covers
printable ASCII. Register extra codepoints with `handwriting.data.glyphs.register_glyph`
before constructing a writer. Unsupported characters raise `KeyError`.

Canonical rows are `[x, y, width, lift]` with positive y upward. A lift ends
the stroke **after** that point. Character indices refer to Unicode codepoints
and -1 represents unaligned points or connectors. Decoded arrays omit width.
R1 includes the initial offset and pen-up jumps in its deltas. R2 uses one
move token per stroke, including dots, and angles in radians.

## Prepare BRUSH

Use trusted pickle files under `data/raw/BRUSH/<writer>/<drawing>`.
Set `y_down=False` for input with upward-positive y.

```python
import json
from pathlib import Path
from handwriting.data.brush import load_brush, save_processed_dataset, load_processed_dataset
from handwriting.data.splits import build_frozen_splits

cache = Path("data/processed/brush")
save_processed_dataset(load_brush("data/raw/BRUSH"), cache)
samples = load_processed_dataset(cache)
splits = build_frozen_splits(samples)
(cache / "splits.json").write_text(json.dumps(splits, ensure_ascii=False), encoding="utf-8")
print(splits["split_hash"])
```

The manifest uses writer-scoped sample IDs. Each K uses a longer prefix of
the same writer-specific permutation and evaluates all remaining samples.
Writers with at most K samples are omitted for that K. Store the split hash
with each run as described in [the ledger guide](experiments/README.md).

## Import and render a reference

```python
from handwriting.ingest import ingest_reference
from handwriting.eval.renderer import export_svg, render_appearance, render_neutral

lines, pen = ingest_reference("notes.pdf", transcript="First line\nSecond line")
neutral = render_neutral(lines[0])             # uint8 gray
colored = render_appearance(lines[0], pen)     # uint8 RGB
export_svg(lines[0], "line.svg", pen)
```

PDFs use vector paths where available and raster recovery per remaining page.
PNG, JPEG and WebP share the skeleton backend. Pass one transcript per detected
line or omit the transcript to leave text empty. Ingested point widths are local
radii. The shared profile and each line's `meta["appearance"]` use full nib
diameter in x-height units. InkSight is optional. To use a downloaded model,
pass `prefer_inksight=True` and an `inksight_predictor` callable taking a uint8
RGB array and returning ordered polylines in image pixels.

### Synthesize from a PDF or photo

Use a trained StrokeFlowIC checkpoint and one transcript per detected ink line.
Separate multiple transcripts with literal newlines in the quoted argument.

```sh
.venv/bin/python scripts/synthesize_from_sample.py \
  --reference notes.pdf --ref-text "A sample of my writing" \
  --target-text "A new message in the same handwriting" \
  --checkpoint checkpoints/champ_v2_static/model.pt \
  --htr-checkpoint checkpoints/eval/htr.pt --out-dir outputs/demo \
  --adapt-steps 100 --adapt-rank 8
```

The CLI accepts open PDF paths, filled brush outlines and photos. It uses
the supplied transcript for forced alignment and warns if no CTC path exists.
Adaptation is optional and lasts only for this invocation. Omit
`--adapt-steps` for in-context generation. Use `--line-width` to change
the default 22-character wrap. The output directory contains vector ink in
`synthesized.svg`, a pen rendering in `synthesized_appearance.png` and a
side-by-side preview in `comparison.png`.

## Train and evaluate online models

After preparing the frozen splits, run

```sh
.venv/bin/python scripts/train_eval_models.py --epochs 1 --k 5
```

This writes `htr.pt`, `writer.pt` and `metrics.json` to `checkpoints/eval/`.
The CLI uses training writers for the vocabulary and classifier, evaluates real
held-out queries against same-split galleries, and records the split hash.
For a smoke run, add `--max-train-steps 2 --max-targets-per-writer 1 --output-dir checkpoints/eval/smoke`.
Training scripts prefer CUDA, then MPS, then CPU. Use `--device` to override.
CUDA uses bf16 autocast by default. Pass `--no-amp-bf16` to disable it.
The CTC loss runs on CPU in float32 and returns to the training device.

```python
import torch
from handwriting.eval.online_htr import CharVocab, OnlineCTCHTR
from handwriting.eval.writer_id import OnlineWriterEncoder
from handwriting.eval.suite import EvalCase, evaluate

h = torch.load("checkpoints/eval/htr.pt", map_location="cpu", weights_only=True)
w = torch.load("checkpoints/eval/writer.pt", map_location="cpu", weights_only=True)
htr = OnlineCTCHTR(CharVocab(h["tokens"][2:]))
writer = OnlineWriterEncoder(len(w["writer_ids"]))
htr.load_state_dict(h["state_dict"])
writer.load_state_dict(w["state_dict"])
# Use one K-shot reference set per writer and separate held-out samples.
metrics = evaluate([EvalCase(generated, held_out)], references, htr, writer)
```

HTR takes batch-first R1 deltas and returns log probabilities and lengths.
`forced_align` consumes one unpadded output and returns half-open character
spans in stride-two output frames. CER counts insertions against the preceding
reference character, or the first for leading insertions. The suite floors
seen CER at 1e-8 for the ratio. Diversity compares within-writer variation
on repeated identical text and returns zero if real variance is unavailable.
Verification EER requires at least two gallery writers. Use `save_audit_grid`
in `handwriting.eval.renderer` for comparisons and `append_ledger_row` in
`handwriting.eval.suite` to record a completed experiment.

## Run a generation experiment

From the repository root, with the frozen dataset and matching online
evaluator checkpoints available, run one YAML configuration per arm.

```sh
.venv/bin/python scripts/run_experiment.py --config configs/exp_002_r2.yaml
.venv/bin/python scripts/run_experiment.py --config configs/exp_003_fact.yaml \
  --device cpu --max-steps 2 --eval-k 1 --max-eval-writers 2 \
  --max-targets-per-writer 1 --no-ledger --exp-id pen_smoke
```

Validation is the default. Use `--split test` for the frozen test manifest.
For isolated fixtures, `--data-dir` and `--eval-dir` point to a processed
dataset and matching evaluator checkpoints. The runner checks the split
hash, writer partitions and evaluator metadata before training.

| Config | Named arms (suffixes) | Training budget per arm |
| --- | --- | --- |
| exp_001 | MDN on R1 | 3000 steps |
| exp_002 | _r1, _r2 | 15 min each, 25 min unsuffixed |
| exp_003 | _deq, _fact | 15 |
| exp_004 | _soft, _hard, _none | 20 |
| exp_005 | _on, _off (character dropout) | 20 |
| exp_006 | _brush, _synth (15 min synthetic + 15 min BRUSH) | 30 |
| exp_007 | _off, _on (moment supervision) | 20 |
| exp_008 | ICL and LoRA-4 at K = 1, 3, 5, 10, 25 | 30 |

For EXP-002 through EXP-007 the unsuffixed config runs the first arm in
the table. YAML `extends` inherits a sibling file, merging individual
`model_args` keys. R1 is the default for later ablations. Training stops
at the time budget or `--max-steps`, whichever comes first. A step cap
allows synthetic pretraining up to half the steps. The effective batch
is accumulated in smaller batches to limit memory use.

Each ID gets `checkpoints/<id>/model.pt` and `outputs/<id>/` containing
the resolved config, metrics and audit grid. Use a fresh `--exp-id` for
reruns. Completed runs append to the ledger unless `--no-ledger` is set.
EXP-008 also writes `adaptation_curve.json` and `adaptation_curve.png`.
Its main metrics and grid use the adapted model at K=5. Passing
`--eval-k` restricts the sweep to that K.

Both model classes accept a training-only `CharVocab`. Use
`batch = model.prepare_batch([(references, target)])` and
`model.loss(batch)["loss"].backward()` for training. For generation,
`model.eval().sample(references, text)` returns a canonical sample.
`sample_many(references, texts)` reuses the writer encoding. Pass
`nfe`, `solver` and `cfg_scale` for StrokeFlow or `bias` for the MDN.
For unsegmented transcripts, `handwriting.model.conditioning.align_reference`
uses the online CTC recognizer and leaves low-confidence words unaligned.

### Absolute-coordinate EXP-002

Build the two BRUSH caches from the frozen partition, then run the 64-phrase
overfit check for the desired representation.

```sh
.venv/bin/python scripts/precompute_cache.py --workers 10
.venv/bin/python scripts/gate0_overfit.py --repr r2_abs
.venv/bin/python scripts/gate0_overfit.py --repr r1_abs
```

Each cache in `data/processed/cache/<representation>/` contains packed
float32 residuals and train-writer statistics. R2 fits use tolerance 0.02.
R1 uses step 0.10. For finer R1 sampling, build with `--repr r1_abs --step 0.05`
in a separate `--cache-dir` and set `model_args.step` to 0.05 in the config.
The runner checks the split hash, representation and resolution.

Gate 0 writes `metrics.json` and `audit_grid.png` under
`outputs/gate0_<representation>/`. It disables augmentation, random prompt
cropping and condition dropout. Sampling uses predicted durations and both
guidance scales set to one. Check that both `flow_blind_ratio` and
`cer_overall` are below 0.15 before starting the corresponding experiment.

```sh
.venv/bin/python scripts/run_experiment.py --config configs/exp_002_r2_abs.yaml
.venv/bin/python scripts/run_experiment.py --config configs/exp_002_r1_abs.yaml
```

These arms sample complete training targets within the token cap, batch by
length, and apply the same affine transform to a writer's prompt and target.
During training random reference slices supply keys and values
shared across the six blocks (`static_reference: true`). The default schedule
uses uniform timestep sampling, 100 warmup steps and cosine decay to step 3000,
with validation snapshots every 500 steps. Sampling uses 40 Euler evaluations
and text/style guidance of 1.5 each. Override these with `--eval-nfe`,
`--eval-cfg-text` and `--eval-cfg-style`. The shorter `--cfg-text` and
`--cfg-style` aliases still work. `--output-root` relocates outputs, checkpoints
and the ledger together.

### Champion v2

Both Wave 2 arms use the R2 absolute cache. Run each config with
`scripts/run_experiment.py --config configs/<name>.yaml`.
`champ_v2_static` trains for 3,000 synthetic and 9,000 BRUSH steps.
`champ_v2_prefix` uses 2,000 synthetic and 6,000 BRUSH steps.
Checkpoints include raw and EMA weights. Evaluation and synthesis prefer
EMA weights when available.

Validation reports CER with ground-truth character durations and the mean
absolute slant difference between each real target and its same-writer
references. The `_ci_lo` and `_ci_hi` fields give 95% percentile intervals
from 1,000 writer resamples with a fixed retrieval gallery.

Follow the [Wave 2 selection rule](docs/FABLE_AUDIT_V4_CHAMPION.md).
Among validation settings with writer Top-1 of at least 45%, select the
lowest CER and break ties by lower EER. For `champ_v2_kshot_lora8`, pass
the chosen `--init-checkpoint`, `--cfg-text`, `--cfg-style` and any tuned
`--pen-threshold` to either runner. The checkpoint determines the reference
architecture. The sweep compares in-context generation and rank-8 LoRA at
K = 1, 3, 5, 10 and 25. Reserve `--split test` for the single final evaluation
with frozen settings and a fresh experiment ID.

### Gate 1 and the absolute-coordinate ablations on Modal

With Modal 1.4 configured and the caches and frozen evaluators available locally,
sync the inputs once. The second command starts a paid L40S run.

```sh
.venv/bin/python -m modal run scripts/modal_runner.py --sync-only
.venv/bin/python -m modal run scripts/modal_runner.py --skip-sync --configs configs/gate1_r2_abs.yaml
```

Gate 1 trains one model with batch size 64. It scores the same prompts and
noise seeds at guidance (1, 1) and (1.5, 1.5). In `metrics.json`, compare
`cfg_1_1_cer_overall` with `cfg_1.5_1.5_cer_overall`. The unprefixed metrics
and grid use (1.5, 1.5). An explicit guidance override on `run_experiment.py`
selects a single setting.

To run multiple arms in parallel, pass comma-separated config paths.

```sh
.venv/bin/python -m modal run scripts/modal_runner.py --skip-sync \
  --configs configs/exp_002_r2_abs.yaml,configs/exp_002_r1_abs.yaml,configs/exp_001.yaml
```

Use the named EXP-003 through EXP-007 arms above with `_abs` appended, and
`exp_008_abs.yaml` for the adaptation sweep. Each inherits the R2 absolute
configuration. EXP-006 synth fits a reusable pool of 256 synthetic writers
using train transcripts and BRUSH statistics. Its 3000 steps split evenly
between synthetic and BRUSH data.

The runner defaults to 15 targets per validation writer. Each worker has a
40-minute timeout and persists its checkpoint and audits under
`/vol/runs/<id>/`. The local runner verifies the returned artifacts, saves them
under `outputs/<id>/`, and appends the local Git SHA and metrics to the ledger.
Use `--no-append-ledger` for smoke runs and a fresh `--exp-suffix _trial2`
for reruns. Sync skips existing files and rejects size differences.
