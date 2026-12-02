"""Download a Roboflow Universe dataset in YOLOv8 format.

Requires a free Roboflow account: put the key in .env as ROBOFLOW_API_KEY (see
.env.example) and install the client with ``pip install -e ".[data]"``.

Example:
    python scripts/download_roboflow.py --workspace <workspace> --project <project> \
        --version 1 --out data/raw/fire-smoke

Check the license of every dataset you download before using or redistributing it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from classroom_guardian.config import load_env_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", required=True, help="Roboflow workspace slug")
    parser.add_argument("--project", required=True, help="Roboflow project slug")
    parser.add_argument("--version", required=True, type=int, help="Dataset version number")
    parser.add_argument("--format", default="yolov8", help="Export format (default: yolov8)")
    parser.add_argument("--out", type=Path, help="Target folder (default: data/raw/<project>)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_env_file()
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print("ROBOFLOW_API_KEY is not set. Add it to .env (see .env.example).", file=sys.stderr)
        return 2
    try:
        from roboflow import Roboflow
    except ImportError:
        print('The Roboflow client is missing: pip install -e ".[data]"', file=sys.stderr)
        return 2

    out = args.out or Path("data/raw") / args.project
    out.parent.mkdir(parents=True, exist_ok=True)
    project = Roboflow(api_key=api_key).workspace(args.workspace).project(args.project)
    dataset = project.version(args.version).download(args.format, location=str(out))
    print(f"Downloaded {args.workspace}/{args.project} v{args.version} to {dataset.location}")
    print("Remember to check this dataset's license on its Roboflow Universe page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
