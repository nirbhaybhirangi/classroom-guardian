from pathlib import Path

import cv2
import numpy as np
import pytest

from classroom_guardian.augment import (
    augment_dataset,
    augment_image,
    build_transform,
    draw_yolo_boxes,
    load_augment_config,
    sanitize_boxes,
    yolo_to_pixels,
)
from classroom_guardian.dataset import read_yolo_labels, write_yolo_labels

ROOT = Path(__file__).resolve().parents[1]


def synthetic_image(width=200, height=100, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)


def assert_boxes_close(actual, expected, tol=1e-5):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        assert a[0] == e[0]
        assert a[1:] == pytest.approx(e[1:], abs=tol)


def only(name, **params):
    return {"transforms": [{"name": name, "p": 1.0, **params}], "bbox": {"min_visibility": 0.0}}


def test_horizontal_flip_mirrors_known_box():
    image = synthetic_image()
    box = (0, 0.25, 0.5, 0.2, 0.4)  # left half of the image
    out_image, out_boxes = augment_image(build_transform(only("horizontal_flip")), image, [box])
    assert np.array_equal(out_image, image[:, ::-1])
    assert len(out_boxes) == 1
    cls_id, cx, cy, w, h = out_boxes[0]
    assert cls_id == 0
    assert (cx, cy, w, h) == pytest.approx((0.75, 0.5, 0.2, 0.4))


def test_flip_then_pixel_box_covers_same_content():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[30:70, 20:60] = 255  # white square, box (20, 30, 60, 70)
    box = (1, 40 / 200, 50 / 100, 40 / 200, 40 / 100)
    out_image, out_boxes = augment_image(build_transform(only("horizontal_flip")), image, [box])
    x1, y1, x2, y2 = yolo_to_pixels(out_boxes[0], 200, 100)
    assert (x1, y1, x2, y2) == (140, 30, 180, 70)
    assert out_image[y1:y2, x1:x2].min() == 255


def test_photometric_transforms_keep_boxes():
    boxes = [(0, 0.3, 0.4, 0.2, 0.3), (2, 0.7, 0.6, 0.1, 0.2)]
    for name, params in [
        ("brightness_contrast", {}),
        ("low_light", {"gamma_limit": (150, 200)}),
        ("gaussian_noise", {"std_range": (0.05, 0.1)}),
        ("jpeg_compression", {"quality_range": (20, 40)}),
        ("downscale", {"scale_range": (0.4, 0.5)}),
    ]:
        _, out = augment_image(build_transform(only(name, **params)), synthetic_image(), boxes)
        assert_boxes_close(out, boxes)


def test_low_light_darkens_image():
    image = np.full((50, 50, 3), 128, dtype=np.uint8)
    out, _ = augment_image(build_transform(only("low_light", gamma_limit=(200, 200))), image, [])
    assert out.mean() < image.mean() * 0.6


def test_safe_crop_keeps_every_box():
    boxes = [(0, 0.1, 0.1, 0.1, 0.1), (1, 0.9, 0.9, 0.1, 0.1)]
    transform = build_transform(only("safe_crop"), seed=1)
    for _ in range(5):
        _, out = augment_image(transform, synthetic_image(), boxes)
        assert sorted(b[0] for b in out) == [0, 1]


def test_scale_rotate_boxes_stay_valid():
    transform = build_transform(only("scale_rotate", scale=(0.8, 1.2), rotate=(-10, 10)), seed=3)
    for _ in range(10):
        _, out = augment_image(transform, synthetic_image(), [(0, 0.5, 0.5, 0.3, 0.5)])
        for _, cx, cy, w, h in out:
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            assert min(x1, y1) >= -1e-6
            assert max(x2, y2) <= 1.0 + 1e-6


def test_default_config_is_deterministic_with_seed():
    cfg = load_augment_config(ROOT / "configs" / "augment.yaml")
    boxes = [(0, 0.5, 0.5, 0.2, 0.4), (1, 0.2, 0.3, 0.1, 0.2)]
    runs = []
    for _ in range(2):
        transform = build_transform(cfg, seed=7)
        runs.append([augment_image(transform, synthetic_image(), boxes) for _ in range(3)])
    for (img_a, boxes_a), (img_b, boxes_b) in zip(*runs, strict=True):
        assert np.array_equal(img_a, img_b)
        assert_boxes_close(boxes_a, boxes_b)


def test_unknown_transform_name():
    with pytest.raises(ValueError, match="Unknown transform"):
        build_transform({"transforms": [{"name": "teleport"}]})


def test_sanitize_clips_and_drops():
    boxes = [(0, 0.95, 0.5, 0.2, 0.2), (1, 1.5, 0.5, 0.1, 0.1)]
    clean = sanitize_boxes(boxes)
    assert len(clean) == 1
    assert_boxes_close(clean, [(0, 0.925, 0.5, 0.15, 0.2)])


def test_yolo_labels_round_trip(tmp_path):
    boxes = [(0, 0.5, 0.5, 0.25, 0.75), (3, 0.123456, 0.654321, 0.1, 0.2)]
    path = tmp_path / "labels" / "a.txt"
    write_yolo_labels(path, boxes)
    assert_boxes_close(read_yolo_labels(path), boxes)
    write_yolo_labels(path, [])
    assert read_yolo_labels(path) == []
    assert read_yolo_labels(tmp_path / "missing.txt") == []


def test_bad_label_line(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("0 0.5 0.5\n")
    with pytest.raises(ValueError, match="expected 5 values"):
        read_yolo_labels(path)


def test_augment_dataset_writes_copies(tmp_path):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    for i in range(2):
        cv2.imwrite(str(src / "images" / f"img{i}.jpg"), synthetic_image(seed=i))
        write_yolo_labels(src / "labels" / f"img{i}.txt", [(0, 0.5, 0.5, 0.3, 0.6)])
    cfg = load_augment_config(ROOT / "configs" / "augment.yaml")

    report = augment_dataset(src, tmp_path / "dst", cfg, copies=2, seed=0)
    images = sorted(p.name for p in (tmp_path / "dst" / "images").iterdir())
    labels = sorted(p.stem for p in (tmp_path / "dst" / "labels").iterdir())
    assert images == [
        "img0.jpg",
        "img0_aug1.jpg",
        "img0_aug2.jpg",
        "img1.jpg",
        "img1_aug1.jpg",
        "img1_aug2.jpg",
    ]
    assert labels == [Path(name).stem for name in images]
    assert report.source_images == 2
    assert report.written_images == 6
    assert report.written_boxes <= 6


def test_draw_yolo_boxes():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_yolo_boxes(image, [(0, 0.5, 0.5, 0.5, 0.5)], names=["person"])
    assert out.sum() > 0 and image.sum() == 0
