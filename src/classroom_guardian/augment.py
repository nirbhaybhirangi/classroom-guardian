"""Bounding-box-aware offline augmentation for YOLO datasets.

Classroom footage is often dark, blurry, low resolution and heavily compressed, and
public datasets for rare events (fights, falls, fire) are small. Augmentation creates
extra training images that look like real CCTV conditions. Geometric transforms
(flip, scale, rotation, crop) move the objects, so their boxes are transformed with
them; ``albumentations`` handles that, and boxes that end up mostly outside the
image are dropped.

The transform list lives in ``configs/augment.yaml`` and uses the short names in
``TRANSFORMS`` below. Any keyword arguments are passed to the albumentations class.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import albumentations as A  # noqa: N812 (the library's documented alias)
import cv2
import numpy as np
import yaml

from classroom_guardian.dataset import YoloBox, find_pairs, read_yolo_labels, write_yolo_labels

logger = logging.getLogger(__name__)

TRANSFORMS: dict[str, Callable[..., A.BasicTransform]] = {
    # geometric (boxes move with the image)
    "horizontal_flip": A.HorizontalFlip,
    "scale_rotate": A.Affine,  # random scale + small rotation
    "safe_crop": A.BBoxSafeRandomCrop,  # random crop that keeps every box
    # photometric (boxes unchanged)
    "brightness_contrast": A.RandomBrightnessContrast,
    "hue_saturation": A.HueSaturationValue,
    "gaussian_blur": A.GaussianBlur,
    "motion_blur": A.MotionBlur,
    "gaussian_noise": A.GaussNoise,
    "low_light": A.RandomGamma,  # gamma > 1 darkens mid-tones like a dim room
    # CCTV degradation
    "jpeg_compression": A.ImageCompression,
    "downscale": A.Downscale,  # downscale then upscale: low-resolution camera
}


def _as_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def build_transform(cfg: dict[str, Any], seed: int | None = None) -> A.Compose:
    """Build an albumentations pipeline from the parsed ``augment.yaml``."""
    transforms = []
    for item in cfg.get("transforms", []):
        params = {k: _as_tuple(v) for k, v in item.items() if k != "name"}
        name = item.get("name")
        if name not in TRANSFORMS:
            raise ValueError(f"Unknown transform '{name}'. Available: {sorted(TRANSFORMS)}")
        transforms.append(TRANSFORMS[name](**params))
    bbox_cfg = cfg.get("bbox", {})
    bbox_params = A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=bbox_cfg.get("min_visibility", 0.3),
        min_area=bbox_cfg.get("min_area", 0.0),
        clip=True,
    )
    return A.Compose(transforms, bbox_params=bbox_params, seed=seed)


def load_augment_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Augmentation config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def sanitize_boxes(boxes: Sequence[YoloBox]) -> list[YoloBox]:
    """Clip YOLO boxes to the image and drop empty ones (public labels can be sloppy)."""
    clean = []
    for cls_id, cx, cy, w, h in boxes:
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            continue
        clean.append((cls_id, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return clean


def augment_image(
    transform: A.Compose, image: np.ndarray, boxes: Sequence[YoloBox]
) -> tuple[np.ndarray, list[YoloBox]]:
    """Apply ``transform`` to one image and its YOLO boxes."""
    boxes = sanitize_boxes(boxes)
    out = transform(
        image=image,
        bboxes=[b[1:] for b in boxes],
        class_labels=[b[0] for b in boxes],
    )
    new_boxes = [
        (int(cls_id), float(cx), float(cy), float(w), float(h))
        for (cx, cy, w, h), cls_id in zip(out["bboxes"], out["class_labels"], strict=True)
    ]
    return out["image"], new_boxes


@dataclass
class AugmentReport:
    source_images: int = 0
    written_images: int = 0
    source_boxes: int = 0
    written_boxes: int = 0


def augment_dataset(
    src: str | Path,
    dst: str | Path,
    cfg: dict[str, Any],
    copies: int = 3,
    seed: int = 0,
    keep_originals: bool = True,
) -> AugmentReport:
    """Write ``copies`` augmented versions of every image in ``src`` to ``dst``.

    ``src`` and ``dst`` use the ``images/`` + ``labels/`` layout. Augmented files are
    named ``<stem>_aug<i>.jpg``. Only augment the training split: augmenting before the
    train/val/test split would leak near-duplicates of test images into training.
    """
    if copies < 0:
        raise ValueError("copies must be >= 0")
    src, dst = Path(src), Path(dst)
    pairs = find_pairs(src)
    if not pairs:
        raise ValueError(f"No images found under {src} (expected an images/ folder)")
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    transform = build_transform(cfg, seed=seed)
    report = AugmentReport()
    for image_path, label_path in pairs:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Skipping unreadable image %s", image_path)
            continue
        boxes = read_yolo_labels(label_path)
        report.source_images += 1
        report.source_boxes += len(boxes)
        if keep_originals:
            shutil.copy2(image_path, dst / "images" / image_path.name)
            write_yolo_labels(dst / "labels" / f"{image_path.stem}.txt", boxes)
            report.written_images += 1
            report.written_boxes += len(boxes)
        for i in range(copies):
            new_image, new_boxes = augment_image(transform, image, boxes)
            stem = f"{image_path.stem}_aug{i + 1}"
            cv2.imwrite(str(dst / "images" / f"{stem}.jpg"), new_image)
            write_yolo_labels(dst / "labels" / f"{stem}.txt", new_boxes)
            report.written_images += 1
            report.written_boxes += len(new_boxes)
    logger.info("Augmentation done: %s", report)
    return report


def yolo_to_pixels(box: YoloBox, width: int, height: int) -> tuple[int, int, int, int]:
    """YOLO box -> integer pixel (x1, y1, x2, y2); handy for previews."""
    _, cx, cy, w, h = box
    return (
        round((cx - w / 2) * width),
        round((cy - h / 2) * height),
        round((cx + w / 2) * width),
        round((cy + h / 2) * height),
    )


def draw_yolo_boxes(
    image: np.ndarray, boxes: Sequence[YoloBox], names: Sequence[str] | None = None
) -> np.ndarray:
    """Draw YOLO boxes on a copy of the image to visually check augmented labels."""
    out = image.copy()
    height, width = out.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = yolo_to_pixels(box, width, height)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = names[box[0]] if names and box[0] < len(names) else str(box[0])
        cv2.putText(
            out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )
    return out
