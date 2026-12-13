"""Reproducible Task 01 smoke benchmark. No external dataset required."""

import numpy as np

from ..data.synthetic import SyntheticWriterGenerator
from .metrics import reconstruction_metrics
from .r1_arclength import decode_r1, encode_r1
from .r2_bezier import decode_r2, encode_r2

SENTENCES = (
    "The quick brown fox jumps over 7 lazy dogs.",
    "Sphinx of black quartz, judge my vow!",
    "Are 27 eager artists ready to try again?",
)


def run_benchmark():
    """Return per-sentence rows. Exercise all join modes with distinct writers."""
    rows = []
    for seed, (sentence, mode) in enumerate(zip(SENTENCES, ("none", "partial", "full")), 42):
        sample = SyntheticWriterGenerator(seed=seed, join_mode=mode).generate(sentence)
        r1, _ = encode_r1(sample)
        r2 = encode_r2(sample)
        rows.append(
            dict(
                sentence=sentence,
                join_mode=mode,
                r1_steps=len(r1),
                r2_tokens=len(r2),
                r1=reconstruction_metrics(sample, decode_r1(r1)),
                r2=reconstruction_metrics(sample, decode_r2(r2)),
            )
        )
    return rows


if __name__ == "__main__":
    rows = run_benchmark()
    for row in rows:
        print(
            row["sentence"],
            row["join_mode"],
            row["r1_steps"],
            row["r2_tokens"],
            f"{row['r1']['chamfer']:.6f}",
            f"{row['r2']['chamfer']:.6f}",
        )
    r1 = sum(row["r1_steps"] for row in rows)
    r2 = sum(row["r2_tokens"] for row in rows)
    print(f"{r1} R1 steps / {r2} R2 tokens = {r1 / r2:.3f}x sequence compression")
    for name in ("r1", "r2"):
        print(
            name,
            {
                key: round(float(np.mean([r[name][key] for r in rows])), 6)
                for key in ("chamfer", "iou", "l1")
            },
        )
