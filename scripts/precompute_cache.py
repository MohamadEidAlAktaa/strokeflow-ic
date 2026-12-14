"""Build train-normalized BRUSH caches for the absolute-coordinate experiments."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from handwriting.data.brush import load_frozen_dataset
from handwriting.data.cache import build_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/brush")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/cache"))
    parser.add_argument(
        "--representation", "--repr", choices=("r1_abs", "r2_abs", "both"), default="both"
    )
    parser.add_argument("--step", type=float, choices=(0.05, 0.10), default=0.10)
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1))
    args = parser.parse_args()
    splits, lookup, _ = load_frozen_dataset(args.data_dir)
    for name in ("r2_abs", "r1_abs"):
        if args.representation in (name, "both"):
            start = perf_counter()
            dest = args.cache_dir / name
            print(f"Fitting {len(lookup)} samples for {dest}", flush=True)
            stats = build_cache(
                lookup.values(), splits, dest, name, step=args.step, workers=args.workers
            )
            print(f"{stats} in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
