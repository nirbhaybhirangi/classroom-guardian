"""Seeded 80/10/10 train/val/test split of a YOLO dataset, stratified by class.

Example:
    python scripts/split_dataset.py --src data/merged --dst data/split --seed 42

Same as ``guardian split``; kept as a script for notebooks and shell pipelines.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from classroom_guardian.dataset import split_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True, help="Folder with images/ and labels/")
    parser.add_argument("--dst", type=Path, required=True, help="Output folder")
    parser.add_argument("--ratios", default="0.8,0.1,0.1", help="train,val,test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stratify", action="store_true", help="Plain random split")
    args = parser.parse_args(argv)

    ratios = tuple(float(x) for x in args.ratios.split(","))
    counts = split_dataset(args.src, args.dst, ratios=ratios, seed=args.seed,
                           stratify=not args.no_stratify)  # fmt: skip
    print(f"{counts} -> {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
