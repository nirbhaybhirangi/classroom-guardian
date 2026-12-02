from collections import Counter

import cv2
import numpy as np
import pytest
import yaml

from classroom_guardian.dataset import (
    MergeSource,
    find_pairs,
    load_class_names,
    load_merge_config,
    merge_datasets,
    read_yolo_labels,
    split_dataset,
    write_yolo_labels,
)

TINY = np.zeros((8, 8, 3), dtype=np.uint8)


def make_dataset(root, class_per_image, prefix="img"):
    """Tiny synthetic YOLO dataset: one box of the given class per image (None = background)."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    for i, cls_id in enumerate(class_per_image):
        cv2.imwrite(str(root / "images" / f"{prefix}{i:03d}.png"), TINY)
        boxes = [] if cls_id is None else [(cls_id, 0.5, 0.5, 0.2, 0.2)]
        write_yolo_labels(root / "labels" / f"{prefix}{i:03d}.txt", boxes)


def split_classes(dst, split):
    counts = Counter()
    for _, label in find_pairs(dst / split):
        classes = [b[0] for b in read_yolo_labels(label)]
        counts[classes[0] if classes else None] += 1
    return counts


def test_split_80_10_10_and_stratified(tmp_path):
    make_dataset(tmp_path / "src", [0] * 60 + [1] * 30 + [None] * 10)
    counts = split_dataset(tmp_path / "src", tmp_path / "out", seed=1, names=["person", "fire"])
    assert counts == {"train": 80, "val": 10, "test": 10}
    assert split_classes(tmp_path / "out", "val") == {0: 6, 1: 3, None: 1}
    assert split_classes(tmp_path / "out", "test") == {0: 6, 1: 3, None: 1}

    data = yaml.safe_load((tmp_path / "out" / "data.yaml").read_text())
    assert data["train"] == "train/images"
    assert data["names"] == {0: "person", 1: "fire"}


def test_split_has_no_overlap_and_is_reproducible(tmp_path):
    make_dataset(tmp_path / "src", [0, 1, 2] * 20)
    split_dataset(tmp_path / "src", tmp_path / "a", seed=5)
    split_dataset(tmp_path / "src", tmp_path / "b", seed=5)
    names = {}
    for split in ("train", "val", "test"):
        a = {p.name for p in (tmp_path / "a" / split / "images").iterdir()}
        b = {p.name for p in (tmp_path / "b" / split / "images").iterdir()}
        assert a == b
        names[split] = a
    assert not names["train"] & names["val"]
    assert not names["train"] & names["test"]
    assert not names["val"] & names["test"]
    assert sum(len(v) for v in names.values()) == 60


def test_rare_class_reaches_val_and_test(tmp_path):
    # Images with both a common (0) and a rare (1) class are grouped by the rare one.
    root = tmp_path / "src"
    (root / "images").mkdir(parents=True)
    for i in range(50):
        cv2.imwrite(str(root / "images" / f"x{i}.png"), TINY)
        boxes = [(0, 0.5, 0.5, 0.1, 0.1)]
        if i < 10:
            boxes.append((1, 0.2, 0.2, 0.1, 0.1))
        write_yolo_labels(root / "labels" / f"x{i}.txt", boxes)
    split_dataset(root, tmp_path / "out", seed=0)
    for split in ("val", "test"):
        has_rare = [
            any(b[0] == 1 for b in read_yolo_labels(label))
            for _, label in find_pairs(tmp_path / "out" / split)
        ]
        assert sum(has_rare) == 1


def test_split_validates_input(tmp_path):
    make_dataset(tmp_path / "src", [0] * 5)
    with pytest.raises(ValueError, match="ratios"):
        split_dataset(tmp_path / "src", tmp_path / "out", ratios=(0.5, 0.5, 0.5))
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No images"):
        split_dataset(tmp_path / "empty", tmp_path / "out")


def test_merge_remaps_class_ids(tmp_path):
    # Source A calls its classes [Fall-Detected, Person]; source B uses [smoke, fire, other].
    a = tmp_path / "a"
    make_dataset(a / "train", [0, 1, 0], prefix="a")
    (a / "data.yaml").write_text(yaml.safe_dump({"names": ["Fall-Detected", "Person"]}))
    b = tmp_path / "b"
    make_dataset(b / "train", [0, 1, 2], prefix="b")
    (b / "data.yaml").write_text(yaml.safe_dump({"names": {0: "smoke", 1: "fire", 2: "other"}}))

    classes = ["person", "fall", "fire", "smoke"]
    report = merge_datasets(
        [
            MergeSource(a, {"Fall-Detected": "fall", "Person": "person"}),
            MergeSource(b, {"smoke": "smoke", "fire": "fire"}),
        ],
        tmp_path / "merged",
        classes,
    )
    assert report.images == 6
    assert report.boxes == 5
    assert report.dropped_boxes == {"b:other": 1}

    merged = {
        img.stem: [box[0] for box in read_yolo_labels(lbl)]
        for img, lbl in find_pairs(tmp_path / "merged")
    }
    assert merged["s0_a_train_a000"] == [1]  # Fall-Detected -> fall
    assert merged["s0_a_train_a001"] == [0]  # Person -> person
    assert merged["s1_b_train_b000"] == [3]  # smoke
    assert merged["s1_b_train_b001"] == [2]  # fire
    assert merged["s1_b_train_b002"] == []  # dropped class leaves a background image
    assert load_class_names(tmp_path / "merged" / "data.yaml") == classes


def test_merge_rejects_unknown_target(tmp_path):
    a = tmp_path / "a"
    make_dataset(a, [0])
    (a / "data.yaml").write_text(yaml.safe_dump({"names": ["x"]}))
    with pytest.raises(ValueError, match="not in classes"):
        merge_datasets([MergeSource(a, {"x": "unknown"})], tmp_path / "m", ["person"])


def test_load_merge_config(tmp_path):
    path = tmp_path / "merge.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "classes": ["person", "fall"],
                "sources": [{"path": "data/raw/x", "map": {"a": "fall"}}],
            }
        )
    )
    classes, sources = load_merge_config(path)
    assert classes == ["person", "fall"]
    assert sources[0].mapping == {"a": "fall"}
