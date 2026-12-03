"""Measure CPU throughput of the detector, the full pipeline and the noise monitor.

Needs the 'yolo' extra for the video part. Example (the numbers in the README):

    curl -L -o bus.jpg https://ultralytics.com/images/bus.jpg
    python scripts/benchmark_fps.py --image bus.jpg --weights yolov8n.pt --imgsz 640 \
        --runs 100 --out docs/benchmark_cpu.json

The same image is processed repeatedly, so this measures compute speed only, not
accuracy. Use --skip-video to time just the audio monitor (no extra needed).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from classroom_guardian.audio import NoiseMonitor, iter_chunks
from classroom_guardian.config import AudioConfig, GuardianConfig


def _stats(times_s: list[float]) -> dict[str, float]:
    ms = [t * 1000 for t in times_s]
    mean = statistics.fmean(ms)
    return {
        "mean_ms": round(mean, 2),
        "median_ms": round(statistics.median(ms), 2),
        "p95_ms": round(sorted(ms)[int(0.95 * (len(ms) - 1))], 2),
        "fps": round(1000 / mean, 2),
    }


def bench_detector(image: np.ndarray, weights: str, imgsz: int, runs: int, warmup: int) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    for _ in range(warmup):
        model.predict(image, imgsz=imgsz, device="cpu", verbose=False)
    times, stages = [], {"preprocess": [], "inference": [], "postprocess": []}
    for _ in range(runs):
        start = time.perf_counter()
        result = model.predict(image, imgsz=imgsz, device="cpu", verbose=False)[0]
        times.append(time.perf_counter() - start)
        for key in stages:
            stages[key].append(result.speed[key])
    out = _stats(times)
    out["ultralytics_stage_mean_ms"] = {k: round(statistics.fmean(v), 2) for k, v in stages.items()}
    return out


def bench_pipeline(
    image: np.ndarray, weights: str, imgsz: int, runs: int, detect_every: int
) -> dict:
    from classroom_guardian.detection import UltralyticsDetector
    from classroom_guardian.pipeline import ArraySource, Pipeline
    from classroom_guardian.rules import RuleEngine

    detector = UltralyticsDetector(weights, imgsz=imgsz, device="cpu")
    for _ in range(5):
        detector.detect(image)
    pipeline = Pipeline(
        detector, RuleEngine.from_config(GuardianConfig()), detect_every=detect_every
    )
    summary = pipeline.run(ArraySource([image] * runs, fps=25.0))
    return {"detect_every": detect_every, "frames": summary.frames, "fps": round(summary.fps, 2)}


def bench_audio(seconds: float = 60.0, sample_rate: int = 16000) -> dict:
    rng = np.random.default_rng(0)
    signal = (rng.standard_normal(int(seconds * sample_rate)) * 0.05).astype(np.float32)
    monitor = NoiseMonitor(AudioConfig(), sample_rate)
    start = time.perf_counter()
    for chunk in iter_chunks(signal, sample_rate, chunk_s=0.1):
        monitor.feed(chunk)
    elapsed = time.perf_counter() - start
    return {
        "audio_seconds": seconds,
        "sample_rate": sample_rate,
        "windows": monitor.windows,
        "elapsed_s": round(elapsed, 4),
        "realtime_factor": round(seconds / elapsed, 1),
    }


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch
        import ultralytics

        env.update(
            torch=torch.__version__,
            torch_threads=torch.get_num_threads(),
            ultralytics=ultralytics.__version__,
        )
    except ImportError:
        pass
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU throughput benchmark")
    parser.add_argument("--image", type=Path, help="Test image (e.g. Ultralytics bus.jpg)")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--out", type=Path, help="Also write the results as JSON")
    args = parser.parse_args(argv)

    results: dict = {"environment": environment()}
    if not args.skip_video:
        if args.image is None:
            parser.error("--image is required unless --skip-video is given")
        import cv2

        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f"Could not read {args.image}")
        results["settings"] = {
            "weights": args.weights,
            "imgsz": args.imgsz,
            "runs": args.runs,
            "warmup": args.warmup,
            "image": args.image.name,
            "image_size": [image.shape[1], image.shape[0]],
            "device": "cpu",
        }
        results["detector"] = bench_detector(
            image, args.weights, args.imgsz, args.runs, args.warmup
        )
        results["pipeline"] = [
            bench_pipeline(image, args.weights, args.imgsz, args.runs, k) for k in (1, 3)
        ]
    results["audio"] = bench_audio()

    text = json.dumps(results, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
