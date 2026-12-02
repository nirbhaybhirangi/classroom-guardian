"""Merge several YOLO datasets into one, remapping class names to a shared list.

Example:
    python scripts/merge_datasets.py --config configs/merge.example.yaml --dst data/merged

Same as ``guardian merge``; kept as a script for notebooks and shell pipelines.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from classroom_guardian.dataset import load_merge_config, merge_datasets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="Merge YAML")
    parser.add_argument("--dst", type=Path, required=True, help="Output folder")
    args = parser.parse_args(argv)

    classes, sources = load_merge_config(args.config)
    report = merge_datasets(sources, args.dst, classes)
    print(f"Merged {report.images} images and {report.boxes} boxes into {args.dst}")
    print(f"Classes: {classes}")
    for name, count in report.dropped_boxes.most_common():
        print(f"  dropped {count} box(es) of unmapped class {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
