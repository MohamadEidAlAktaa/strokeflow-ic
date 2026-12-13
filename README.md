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
