# Experiment ledger

Append one JSON object per completed run to `ledger.jsonl` (UTF-8, one line per
object). Rows are immutable. For corrections or reruns, append a new row with
a unique run ID and keep the original artifacts. All seven fields are required.

| Field | Meaning |
| --- | --- |
| exp_id | Unique string identifying the experiment and run |
| git_commit | Full Git commit SHA of the code used |
| timestamp | UTC completion time in ISO 8601 format |
| config_path | Repository-relative path to the frozen run configuration |
| split_hash | Lowercase SHA-256 hex digest of the writer split and evaluation manifest from `build_frozen_splits` |
| metrics | Object mapping metric names (include units where relevant) to finite JSON numbers |
| audit_grid_path | Repository-relative path to the reference, generated and held-out comparison PNG |

To reproduce the synthetic representation benchmark after editable installation,
run `.venv/bin/python -m handwriting.repr.benchmark`. It uses fixed seeds and
reports sequence lengths including moves, mean bidirectional Chamfer in
x-height units and neutral raster scores. This smoke test leaves the ledger untouched.
