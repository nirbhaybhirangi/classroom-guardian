# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-02

Open-source re-implementation of the system described in the 2024 GIJET paper
"Classroom Guardian: Detecting Unusual Activities in Classroom using Data Augmentation".

### Added
- `Detector` protocol with an Ultralytics YOLOv8 wrapper (optional `[yolo]` extra) and a
  scripted `FakeDetector` for tests and the offline demo.
- In-house IoU + centroid multi-object tracker (track IDs, age, missed frames, history).
- Rule engine configured from `configs/rules.yaml`: crowd (whole frame and polygon zones),
  fall (aspect ratio persistence, optional centroid drop, custom `fall` class) and generic
  k-of-n class rules for `fight` and `fire`/`smoke`, all with cooldowns.
- Noise monitor: RMS to dBFS over sliding windows for WAV files and microphones (`[audio]`).
- Event log with SQLite, console, JSON Lines and webhook sinks, plus annotated snapshots.
- Video pipeline for webcams, files, RTSP streams and still images, with frame skipping,
  annotated output video and an optional preview window.
- Bbox-aware offline augmentation with albumentations (`configs/augment.yaml`).
- Dataset tools: Roboflow download script, class-remapping merge, seeded stratified
  80/10/10 split.
- `guardian` CLI: `run`, `simulate`, `audio`, `augment`, `split`, `merge`, `events`, `train`.
- Colab notebook for dataset preparation, training on a T4 and evaluation.
- CPU benchmark script, CI on Python 3.11 and 3.12, pre-commit hooks.
