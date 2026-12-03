# Classroom Guardian

Real-time detection of unusual classroom activity (crowding, falls, fights, fire/smoke and excessive noise) from CCTV or webcam video and a microphone, using YOLOv8, OpenCV and data augmentation.

![CI](https://github.com/nirbhaybhirangi/classroom-guardian/actions/workflows/ci.yml/badge.svg)
![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

## Overview

This is an open-source implementation of the system described in our paper, rebuilt in 2026 with tests, CI and a modular design. A classroom camera feed goes through an object detector, a small multi-object tracker and a rule engine. The rules turn detections into alerts only when a condition has held for long enough, which keeps one noisy frame from raising an alarm. Alerts are stored in SQLite with an annotated snapshot and can be sent to a webhook. A separate module watches the microphone level for sustained noise.

Public datasets for rare events such as fights, falls and fires are small and rarely look like classroom CCTV. As in the paper's title, data augmentation is central: a bbox-aware offline pipeline adds low light, motion blur, sensor noise, downscaling and JPEG artefacts, and moves the boxes with every geometric change.

## Key features

- **Pluggable detection**: a one-method `Detector` protocol. YOLOv8 via Ultralytics (default `yolov8n.pt`, COCO `person`) or custom weights with `--weights`. A scripted `FakeDetector` drives the tests and the offline demo.
- **Tracking**: an in-house IoU + centroid tracker (stable IDs, age, missed frames, short history). It is short and fully unit-tested.
- **Rules from YAML**: crowd (whole frame or polygon zones), fall (box aspect ratio persistence, optional sudden centroid drop, or a custom `fall` class), and generic k-of-n rules for `fight`, `fire` and `smoke`. Every rule has a cooldown.
- **Noise monitor**: RMS level in dBFS over sliding windows, from a WAV file or a live microphone.
- **Events**: SQLite log, console, JSON Lines and webhook sinks, plus an annotated snapshot per event.
- **Video pipeline**: webcam, video file, RTSP/HTTP stream or still image. It runs the detector on every k-th frame to save CPU, writes annotated video and has an optional preview window.
- **Augmentation**: albumentations-based, configured in `configs/augment.yaml`, for YOLO-format datasets.
- **Dataset tooling**: Roboflow download, class-remapping merge, seeded stratified 80/10/10 split, training wrapper and a Colab notebook.

## Architecture

```mermaid
flowchart LR
    V[Video source<br/>webcam / file / RTSP / image] --> D[Detector<br/>YOLOv8, every k-th frame]
    D --> T[Tracker<br/>IoU + centroid]
    T --> R[Rule engine<br/>crowd / fall / fight / fire]
    D --> R
    R --> E[Event dispatcher<br/>+ annotated snapshot]
    M[Microphone / WAV] --> A[Noise monitor<br/>RMS dBFS windows]
    A --> E
    E --> S1[(SQLite events.db)]
    E --> S2[Console log]
    E --> S3[JSONL file]
    E --> S4[Webhook POST]
```

Frames come from OpenCV. The detector runs on every k-th frame (`--detect-every`), and its boxes update the tracker. The rule engine gets the detections, the live tracks and a timestamp each time the detector runs. Timestamps come from the video's own frame rate for files and from the wall clock for live sources, so rules behave the same at any processing speed. Each rule keeps its own state (how long a condition has held, a k-of-n window, a cooldown). Alerts go to the dispatcher, which saves the annotated frame and fans the event out to the sinks. The audio path is independent and feeds the same dispatcher.

## Rules

| Alert | Triggers when | Default thresholds (`configs/rules.yaml`) | Needs custom weights? |
|---|---|---|---|
| `crowd` | at least N `person` boxes (conf ≥ 0.4) in the frame, or in a polygon zone (counted by each box's foot point), for T seconds | N = 8 in the frame; example zone `front-door` N = 4; T = 3 s; cooldown 30 s | No (COCO `person`) |
| `fall` | a tracked person's box is wider than tall (w/h > 1.3) for T seconds; optionally only after the box centre dropped by ≥ 0.25 × the standing height within 1 s; or a `fall`/`fallen` class is detected for T seconds | T = 2 s; `require_drop: false`; cooldown 30 s per track | No for the aspect-ratio rule; yes for the `fall` class |
| `fight` | `fight` or `violence` with conf ≥ 0.5 in at least k of the last n processed frames | k = 6, n = 10; cooldown 30 s | Yes |
| `fire` | `fire` or `smoke` with conf ≥ 0.4 in at least k of the last n processed frames | k = 4, n = 10; cooldown 30 s | Yes |
| `noise` | RMS level ≥ threshold for T seconds (0.5 s windows, 0.25 s hop) | -20 dBFS for 2 s; cooldown 30 s | No (audio) |

dBFS is relative to the microphone's digital full scale, not a calibrated sound pressure level, so the noise threshold has to be set for each room and microphone gain. The aspect-ratio fall rule is a heuristic. People lying on a bench, or seen from above, can trigger it, and a person who falls towards the camera may not.

## Quickstart

Offline demo with no model or API key. A synthetic scene with scripted detections runs through the full tracker, rules, events and annotation path:

```bash
git clone https://github.com/nirbhaybhirangi/classroom-guardian.git && cd classroom-guardian
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
guardian simulate --headless --save outputs/synthetic_demo.mp4
guardian events --last 5
```

With a real model on your webcam (downloads `yolov8n.pt`, about 6 MB, on first use):

```bash
pip install -e ".[yolo]"
guardian run --source 0
```

![Synthetic scene with crowd and fall alerts](docs/synthetic_scene_alerts.jpg)

*Synthetic scene from `guardian simulate`. The shapes and their boxes are scripted, so this frame shows the rule, tracking and annotation logic, not detector accuracy.*

## Usage

```bash
# Video file, detector on every 3rd frame, annotated output, no window
guardian run --source lecture.mp4 --detect-every 3 --save outputs/annotated.mp4 --headless

# RTSP camera with custom weights (fight / fire / smoke / fall classes)
guardian run --source rtsp://user:pass@camera/stream --weights best.pt --headless

# Still image: persistence times are switched off because one frame has no duration
guardian run --source bus.jpg --classes person --crowd-min 3 --no-zones --headless --save out.jpg

# Noise monitor on a WAV file or the microphone (pip install -e ".[audio]" for --mic)
python scripts/make_synthetic_wav.py --out outputs/synthetic_classroom_noise.wav
guardian audio --wav outputs/synthetic_classroom_noise.wav
guardian audio --mic --seconds 60

# Event log
guardian events --last 20
guardian events --type fall

# Data preparation and training (see the Training section)
guardian merge --config configs/merge.example.yaml --dst data/merged
guardian split --src data/merged --dst data/split --seed 42
guardian augment --src data/split/train --dst data/split/train_aug --copies 3
guardian train --data data/split/data.yaml --model yolov8n.pt --epochs 50 --device 0
```

`guardian run` options: `--config`, `--weights`, `--conf`, `--imgsz`, `--device`, `--classes`, `--detect-every`, `--crowd-min`, `--no-zones`, `--max-frames`, `--db`, `--snapshots`, `--jsonl`, `--webhook`. Run `guardian <command> --help` for all of them.

Python API:

```python
from classroom_guardian.config import load_config
from classroom_guardian.detection import UltralyticsDetector
from classroom_guardian.events import build_dispatcher
from classroom_guardian.pipeline import Pipeline, open_source
from classroom_guardian.rules import RuleEngine

cfg = load_config("configs/rules.yaml")
pipeline = Pipeline(
    UltralyticsDetector("yolov8n.pt"),
    RuleEngine.from_config(cfg),
    dispatcher=build_dispatcher(db_path="outputs/events.db"),
    detect_every=2,
    zones=cfg.crowd.zones,
)
summary = pipeline.run(open_source("lecture.mp4"), save_path="outputs/annotated.mp4")
print(summary.alerts)
```

## Configuration

Rule thresholds, zones and the noise settings are in `configs/rules.yaml`, and augmentation is in `configs/augment.yaml`. Environment variables (a `.env` file is read automatically; see `.env.example`):

| Variable | Used by | Default | Purpose |
|---|---|---|---|
| `GUARDIAN_DB_PATH` | `run`, `simulate`, `audio`, `events` | `outputs/events.db` | SQLite event log |
| `GUARDIAN_SNAPSHOT_DIR` | `run`, `simulate` | `outputs/snapshots` | Annotated snapshot per event |
| `GUARDIAN_WEBHOOK_URL` | `run`, `audio` | unset | POST each event as JSON |
| `ROBOFLOW_API_KEY` | `scripts/download_roboflow.py` | unset | Dataset download (only for training) |

## Data augmentation

`guardian augment` writes `--copies` augmented versions of every image in a YOLO dataset (`images/` + `labels/`). It uses [albumentations](https://github.com/albumentations-team/albumentations) (MIT), and each transform is listed by a short name in `configs/augment.yaml`:

| Group | Transforms | Why |
|---|---|---|
| Geometry (boxes move with the image) | `horizontal_flip`, `scale_rotate` (zoom 0.85 to 1.15, ±8°), `safe_crop` | camera placement and framing |
| Lighting | `brightness_contrast`, `hue_saturation`, `low_light` (gamma 1.4 to 2.2) | windows, lights off, white balance |
| Camera quality | `motion_blur`, `gaussian_blur`, `gaussian_noise` | movement, focus, sensor noise at night |
| CCTV degradation | `downscale` (down then up), `jpeg_compression` (quality 25 to 60) | low-resolution sensors, heavy stream compression |

Boxes are clipped to the image, and a box is dropped if less than 30% of it remains after a crop or rotation. A fixed `--seed` reproduces the same images. The tests check the box maths directly. For example, a horizontal flip must map a box centred at x = 0.25 to x = 0.75, and the pixels inside the new box must be the original object.

Split first, then augment only the training split. Augmenting before the split would put near-copies of validation and test images into training and inflate the scores.

## Training custom classes

COCO weights only know `person`, so `fight`, `fire`, `smoke` and the `fall` class need a custom model. [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs the whole process on a free Colab T4 GPU: download, merge, split, augment, train, validate (mAP50, mAP50-95, confusion matrix) and export. Locally, the same steps are:

1. **Download.** Search [Roboflow Universe](https://universe.roboflow.com) for fall detection, violence/fight detection and fire/smoke detection datasets with a YOLOv8 export. Check each dataset's license before you use it. Then run `python scripts/download_roboflow.py --workspace <ws> --project <project> --version <n>` (needs `ROBOFLOW_API_KEY` and `pip install -e ".[data]"`).
2. **Merge.** Map each dataset's class names to `[person, fall, fight, fire, smoke]` in a copy of `configs/merge.example.yaml`, then run `guardian merge`.
3. **Split and augment.** `guardian split` (80/10/10, seeded, stratified by each image's rarest class), then `guardian augment` on `train/`.
4. **Train.** `guardian train --data data/split/data.yaml --device 0`, or use the notebook.
5. **Run.** `guardian run --source 0 --weights runs/train/guardian/weights/best.pt`.

No datasets or weights are included in this repository.

## Results

### Real detector output (CPU)

![YOLOv8n person detection and crowd alert on the Ultralytics bus sample image](docs/demo_bus.jpg)

YOLOv8n (COCO weights) on the Ultralytics sample image `bus.jpg`, with the crowd threshold lowered to 3 for this single image. It finds four people. One is at confidence 0.26, below the crowd rule's 0.4 minimum, so the rule counts 3 and raises the alert. The output is resized to 540 px wide for this page. Image: Ultralytics sample asset, <https://ultralytics.com/images/bus.jpg>.

```bash
pip install -e ".[yolo]"
curl -L -o bus.jpg https://ultralytics.com/images/bus.jpg
guardian run --source bus.jpg --classes person --crowd-min 3 --no-zones --headless --save docs/demo_bus.jpg
```

### Speed on a laptop CPU

Measured on an Intel Core i7-1355U laptop (no GPU, Windows 11, PyTorch 2.15.0 CPU, Ultralytics 8.4.225). The same 810×1080 image was processed repeatedly at `imgsz=640`, with 50 timed runs after 10 warm-up runs. Raw output is in [`docs/benchmark_cpu.json`](docs/benchmark_cpu.json).

| Measurement | Result |
|---|---|
| YOLOv8n `predict()` latency, median / mean / p95 | 221 ms / 363 ms / 888 ms |
| YOLOv8n throughput from the median / mean | ~4.5 FPS / 2.8 FPS |
| Ultralytics stage means: preprocess / inference / postprocess | 9.7 ms / 346 ms / 4.4 ms |
| Full pipeline (detect + track + rules + drawing), detector on every frame | 6.2 FPS |
| Full pipeline, detector on every 3rd frame (`--detect-every 3`) | 19.9 FPS |
| Noise monitor, 60 s of 16 kHz audio | 0.03 s (about 2000x real time) |

```bash
python scripts/benchmark_fps.py --image bus.jpg --weights yolov8n.pt --imgsz 640 --runs 50 --out docs/benchmark_cpu.json
```

These are compute-speed numbers only, and they are noisy. The laptop was running other heavy jobs during the measurement, which is why the mean is much higher than the median and why the full-pipeline run (measured separately) came out faster than the detector-only mean. An earlier 100-run attempt under heavier load gave a 798 ms mean latency. Treat the median as the most representative figure, and rerun the script on an idle machine for clean numbers.

### Custom-class accuracy

Pending. The fight, fall and fire/smoke models have not been trained yet. The table will be filled from the notebook's test-split evaluation after a real training run.

| Model | Classes | Train data | mAP50 (test) | mAP50-95 (test) |
|---|---|---|---|---|
| yolov8n + offline augmentation | person, fall, fight, fire, smoke | pending | pending | pending |
| yolov8n without offline augmentation (ablation) | same | pending | pending | pending |

## Project structure

```
classroom-guardian/
├── src/classroom_guardian/
│   ├── detection.py    # Detector protocol, Ultralytics wrapper, FakeDetector
│   ├── tracking.py     # IoU + centroid tracker
│   ├── rules.py        # crowd / fall / class rules, cooldowns, rule engine
│   ├── config.py       # pydantic models for rules.yaml, .env loader
│   ├── audio.py        # RMS/dBFS noise monitor, WAV and microphone sources
│   ├── events.py       # Event model, SQLite / console / JSONL / webhook sinks
│   ├── pipeline.py     # sources, annotation, main loop
│   ├── augment.py      # bbox-aware augmentation
│   ├── dataset.py      # YOLO labels, merge, stratified split
│   ├── train.py        # Ultralytics training / evaluation wrapper
│   ├── simulate.py     # synthetic scene for the offline demo
│   └── cli.py          # guardian CLI
├── configs/            # rules.yaml, augment.yaml, data.yaml, merge.example.yaml
├── scripts/            # Roboflow download, merge, split, benchmark, synthetic WAV
├── notebooks/          # train_colab.ipynb
├── docs/               # demo images, benchmark JSON
└── tests/              # pytest suite (no model, no network)
```

## Testing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

The tests need no Ultralytics install and no network. They cover the tracker, every rule (with scripted detection sequences: persistence, resets, cooldowns, k-of-n, zones, the drop check), dBFS maths and noise triggering on generated sine and noise signals, the box maths in augmentation, split ratios and stratification, dataset merging, all event sinks (the webhook uses `httpx.MockTransport`), the CLI, and the whole pipeline on synthetic frames with a `FakeDetector`.

## Privacy and ethics

- **On-device processing.** Video and audio are processed locally. Nothing leaves the machine unless you configure a webhook, and the webhook sends only event metadata (type, time, counts), not images.
- **No identification.** The system detects people as boxes. It does no face recognition, re-identification across cameras or identity storage, and track IDs reset on every run.
- **Snapshot retention.** Each event saves one annotated frame to `outputs/snapshots`. Delete these on a fixed schedule that matches your institution's policy, restrict who can read the folder, and tell students and staff where cameras and microphones are used.
- **Audio.** The noise monitor computes a loudness level per window and stores only that number in events. It does not record or transcribe speech.
- **Human in the loop.** Alerts are prompts for a person to check, not decisions. The fall and crowd rules are heuristics with false positives and false negatives.

## Roadmap

- Train and publish the custom fight / fall / fire / smoke weights, and fill the accuracy table, including an augmentation ablation.
- Evaluate the rules on labelled classroom video, measuring per-event precision and recall rather than per-frame detection accuracy.
- A pose-based fall rule (keypoints) to replace the aspect-ratio heuristic.
- A Kalman-filter tracker (SORT/ByteTrack) for crowded scenes.
- A small web dashboard for the event log and snapshots.
- Automatic snapshot retention (delete after N days).

## Publication

"Classroom Guardian: Detecting Unusual Activities in Classroom using Data Augmentation." *Grenze International Journal of Engineering and Technology (GIJET)*, June 2024.

Co-authored with my research team at VIT Pune.

## License

AGPL-3.0, see [LICENSE](LICENSE). The project uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Albumentations is MIT. Datasets you download keep their own licenses.
