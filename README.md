# Handwriting

Task 01 provides canonical stroke data, synthetic writers, reference augmentation
and two geometric representations. The research brief and architecture are in
[docs](docs/).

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

## Train and evaluate online models

After preparing the frozen splits, run

```sh
.venv/bin/python scripts/train_eval_models.py --epochs 1 --k 5
```

This writes `htr.pt`, `writer.pt` and `metrics.json` to `checkpoints/eval/`.
The CLI uses training writers for the vocabulary and classifier, evaluates real
held-out queries against same-split galleries, and records the split hash.
For a smoke run, add `--max-train-steps 2 --max-targets-per-writer 1 --output-dir checkpoints/eval/smoke`.
MPS is selected when available. The CTC loss always runs on CPU in float32.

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
