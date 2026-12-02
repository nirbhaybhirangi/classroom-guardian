"""YOLO-format dataset helpers: label I/O, merging with class remapping, and splitting.

A YOLO label file has one line per object: ``class_id cx cy w h``, with the box
centre and size normalised to 0..1 by the image width and height. An image without a
label file (or with an empty one) is a background image.
"""

from __future__ import annotations

import logging
import random
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")

YoloBox = tuple[int, float, float, float, float]  # class_id, cx, cy, w, h


# -- label files -----------------------------------------------------------------


def read_yolo_labels(path: str | Path) -> list[YoloBox]:
    path = Path(path)
    if not path.exists():
        return []
    boxes = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}:{lineno}: expected 5 values, got {len(parts)}")
        cls_id, cx, cy, w, h = int(float(parts[0])), *map(float, parts[1:])
        boxes.append((cls_id, cx, cy, w, h))
    return boxes


def write_yolo_labels(path: str | Path, boxes: Sequence[YoloBox]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def label_path_for(image: Path) -> Path:
    """``.../images/x.jpg`` -> ``.../labels/x.txt`` (the Ultralytics convention)."""
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def find_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    """All (image, label) pairs under ``root`` in any ``images/`` directory, sorted."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    images = [
        p
        for p in root.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and p.parent.name == "images"
    ]
    return [(img, label_path_for(img)) for img in sorted(images)]


def load_class_names(data_yaml: str | Path) -> list[str]:
    """Class names from an Ultralytics/Roboflow ``data.yaml`` (list or {id: name})."""
    data = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8")) or {}
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    if isinstance(names, list):
        return [str(n) for n in names]
    raise ValueError(f"No 'names' list in {data_yaml}")


def write_data_yaml(path: str | Path, root: str | Path, names: Sequence[str]) -> Path:
    """Write a ``data.yaml`` for the train/val/test layout produced by ``split_dataset``."""
    path = Path(path)
    data = {
        "path": str(Path(root).resolve().as_posix()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(names)},
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _copy_pair(image: Path, label: Path, dst_root: Path, name: str | None = None) -> None:
    name = name or image.stem
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    (dst_root / "labels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, dst_root / "images" / f"{name}{image.suffix.lower()}")
    target_label = dst_root / "labels" / f"{name}.txt"
    if label.exists():
        shutil.copy2(label, target_label)
    else:
        target_label.write_text("", encoding="utf-8")


# -- split -----------------------------------------------------------------------


def _allocate(n: int, ratios: Sequence[float]) -> list[int]:
    """Split n items by ratios (train, val, test) with round-half-up; train gets the rest."""
    val = int(n * ratios[1] + 0.5)
    test = int(n * ratios[2] + 0.5)
    if val + test > n:  # very small groups
        test = max(0, n - val)
    return [n - val - test, val, test]


def split_dataset(
    src: str | Path,
    dst: str | Path,
    ratios: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    stratify: bool = True,
    names: Sequence[str] | None = None,
) -> dict[str, int]:
    """Copy a YOLO dataset into ``dst/{train,val,test}/{images,labels}``.

    With ``stratify`` each image is grouped by the rarest class it contains (or
    "background" if it has no boxes) and every group is split with the same ratios,
    so rare classes appear in val and test too. Returns the number of images per split.
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6 or min(ratios) < 0:
        raise ValueError("ratios must be three non-negative numbers that sum to 1")
    src, dst = Path(src), Path(dst)
    pairs = find_pairs(src)
    if not pairs:
        raise ValueError(f"No images found under {src} (expected an images/ folder)")

    labels = {img: [b[0] for b in read_yolo_labels(lbl)] for img, lbl in pairs}
    frequency = Counter(c for classes in labels.values() for c in classes)

    groups: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for img, lbl in pairs:
        classes = labels[img]
        if not stratify:
            key = "all"
        elif not classes:
            key = "background"
        else:
            key = f"class_{min(set(classes), key=lambda c: (frequency[c], c))}"
        groups[key].append((img, lbl))

    rng = random.Random(seed)
    counts = dict.fromkeys(SPLITS, 0)
    for key in sorted(groups):
        members = groups[key]
        rng.shuffle(members)
        sizes = _allocate(len(members), ratios)
        start = 0
        for split, size in zip(SPLITS, sizes, strict=True):
            for img, lbl in members[start : start + size]:
                _copy_pair(img, lbl, dst / split, name=_unique_name(img, src))
            counts[split] += size
            start += size

    if names is None and (src / "data.yaml").exists():
        names = load_class_names(src / "data.yaml")
    if names:
        write_data_yaml(dst / "data.yaml", dst, names)
    logger.info("Split %d images into %s", len(pairs), counts)
    return counts


def _unique_name(image: Path, root: Path) -> str:
    """Flatten nested paths (train/images/a.jpg -> train_a) so names cannot collide."""
    rel = image.relative_to(root).parent.parent
    prefix = "_".join(part for part in rel.parts if part not in ("", "."))
    stem = f"{prefix}_{image.stem}" if prefix else image.stem
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem)


# -- merge -----------------------------------------------------------------------


@dataclass
class MergeSource:
    path: Path
    mapping: dict[str, str]  # source class name -> target class name


@dataclass
class MergeReport:
    images: int = 0
    boxes: int = 0
    dropped_boxes: Counter[str] = field(default_factory=Counter)


def load_merge_config(path: str | Path) -> tuple[list[str], list[MergeSource]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    classes = [str(c) for c in data.get("classes", [])]
    if not classes:
        raise ValueError(f"{path}: 'classes' must list the target class names")
    sources = [
        MergeSource(Path(s["path"]), {str(k): str(v) for k, v in (s.get("map") or {}).items()})
        for s in data.get("sources", [])
    ]
    if not sources:
        raise ValueError(f"{path}: 'sources' is empty")
    return classes, sources


def merge_datasets(
    sources: Sequence[MergeSource], dst: str | Path, classes: Sequence[str]
) -> MergeReport:
    """Merge several YOLO datasets into ``dst/images`` + ``dst/labels`` with new class IDs.

    Each source needs a ``data.yaml`` with its class names. Boxes whose class is not
    in that source's mapping are dropped (and counted in the report).
    """
    dst = Path(dst)
    target_ids = {name: i for i, name in enumerate(classes)}
    report = MergeReport()
    for index, source in enumerate(sources):
        src_names = load_class_names(source.path / "data.yaml")
        for target in source.mapping.values():
            if target not in target_ids:
                raise ValueError(f"Mapping target '{target}' is not in classes {list(classes)}")
        prefix = f"s{index}_{re.sub(r'[^A-Za-z0-9]+', '-', source.path.name)}"
        for img, lbl in find_pairs(source.path):
            kept: list[YoloBox] = []
            for cls_id, cx, cy, w, h in read_yolo_labels(lbl):
                name = src_names[cls_id] if cls_id < len(src_names) else str(cls_id)
                target = source.mapping.get(name)
                if target is None:
                    report.dropped_boxes[f"{source.path.name}:{name}"] += 1
                    continue
                kept.append((target_ids[target], cx, cy, w, h))
            name = f"{prefix}_{_unique_name(img, source.path)}"
            (dst / "images").mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst / "images" / f"{name}{img.suffix.lower()}")
            write_yolo_labels(dst / "labels" / f"{name}.txt", kept)
            report.images += 1
            report.boxes += len(kept)
    (dst / "data.yaml").write_text(
        yaml.safe_dump({"names": {i: n for i, n in enumerate(classes)}}, sort_keys=False),
        encoding="utf-8",
    )
    return report
