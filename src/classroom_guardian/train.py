"""Thin wrapper around Ultralytics training and validation (``pip install -e ".[yolo]"``).

Training custom classes (fight, fall, fire, smoke) needs a GPU to finish in a
reasonable time; ``notebooks/train_colab.ipynb`` runs this on a free Colab T4.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Ultralytics' own online augmentation. Kept moderate because the offline
# augmentation step (guardian augment) already adds blur, noise, low light and
# compression artefacts.
ONLINE_AUGMENT = {
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "degrees": 5.0,
    "translate": 0.1,
    "scale": 0.4,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.0,
    "close_mosaic": 10,
}


def build_train_args(
    data: str | Path,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
    project: str = "runs/train",
    name: str = "guardian",
    patience: int = 20,
    seed: int = 0,
    online_augment: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """Keyword arguments for ``YOLO.train``. Pure function, so it is unit-tested."""
    if epochs < 1 or imgsz < 32 or batch == 0:
        raise ValueError("epochs must be >= 1, imgsz >= 32 and batch != 0")
    data = Path(data)
    if not data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")
    args: dict[str, Any] = {
        "data": str(data),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": project,
        "name": name,
        "patience": patience,
        "seed": seed,
        "deterministic": True,
        "plots": True,
    }
    if device is not None:
        args["device"] = device
    if online_augment:
        args.update(ONLINE_AUGMENT)
    else:
        args.update({key: 0.0 for key in ONLINE_AUGMENT if key != "close_mosaic"})
    args.update(overrides)
    return args


def _load_yolo(model: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError("Training needs the 'yolo' extra: pip install -e \".[yolo]\"") from exc
    return YOLO(model)


def train(
    data: str | Path,
    model: str = "yolov8n.pt",
    model_factory: Callable[[str], Any] = _load_yolo,
    **kwargs: Any,
) -> Path:
    """Train and return the path to the best weights."""
    args = build_train_args(data, **kwargs)
    logger.info("Training %s with %s", model, args)
    yolo = model_factory(model)
    yolo.train(**args)
    save_dir = Path(yolo.trainer.save_dir)
    return save_dir / "weights" / "best.pt"


def evaluate(
    weights: str | Path,
    data: str | Path,
    split: str = "test",
    imgsz: int = 640,
    model_factory: Callable[[str], Any] = _load_yolo,
) -> dict[str, float]:
    """Validate weights on a split and return the headline detection metrics."""
    metrics = model_factory(str(weights)).val(data=str(data), split=split, imgsz=imgsz)
    box = metrics.box
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
    }
