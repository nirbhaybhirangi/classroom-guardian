"""Command-line interface: ``guardian <command>``."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Annotated

import typer

from classroom_guardian.config import GuardianConfig, load_config, load_env_file

app = typer.Typer(
    help="Detect unusual classroom activity in video and audio.",
    no_args_is_help=True,
    add_completion=False,
)

DEFAULT_RULES = Path("configs/rules.yaml")
DEFAULT_AUGMENT = Path("configs/augment.yaml")

ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Rules YAML (default: configs/rules.yaml if present)."),
]
DbOpt = Annotated[
    Path,
    typer.Option("--db", envvar="GUARDIAN_DB_PATH", help="SQLite event log."),
]
SnapshotOpt = Annotated[
    Path,
    typer.Option("--snapshots", envvar="GUARDIAN_SNAPSHOT_DIR", help="Folder for event snapshots."),
]
WebhookOpt = Annotated[
    str | None,
    typer.Option("--webhook", envvar="GUARDIAN_WEBHOOK_URL", help="POST events to this URL."),
]
JsonlOpt = Annotated[Path | None, typer.Option("--jsonl", help="Also append events to a file.")]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    load_env_file()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _rules_config(path: Path | None) -> GuardianConfig:
    if path is None and DEFAULT_RULES.exists():
        path = DEFAULT_RULES
    if path is None:
        logging.getLogger(__name__).info("No rules file found, using built-in defaults")
    return load_config(path)


def _print_summary(summary, db: Path | None) -> None:
    if summary.frames == 1:
        typer.echo(f"Processed 1 image in {summary.elapsed_s:.1f}s (includes model warm-up)")
    else:
        typer.echo(
            f"Processed {summary.frames} frames ({summary.detector_runs} detector runs) "
            f"in {summary.elapsed_s:.1f}s = {summary.fps:.1f} FPS"
        )
    if summary.alerts:
        for kind, count in sorted(summary.alerts.items()):
            typer.echo(f"  {kind}: {count} alert(s)")
        if db:
            typer.echo(f"Events stored in {db} (see: guardian events --db {db})")
    else:
        typer.echo("No alerts.")


@app.command()
def run(
    source: Annotated[str, typer.Option("--source", "-s", help="Webcam index, file or URL.")] = "0",
    weights: Annotated[str, typer.Option(help="YOLO weights (custom for fight/fire/fall).")] = (
        "yolov8n.pt"
    ),
    config: ConfigOpt = None,
    headless: Annotated[bool, typer.Option(help="Do not open a preview window.")] = False,
    save: Annotated[Path | None, typer.Option(help="Write annotated video (or image).")] = None,
    detect_every: Annotated[int, typer.Option(help="Run the detector every k-th frame.")] = 1,
    conf: Annotated[float, typer.Option(help="Detector confidence threshold.")] = 0.25,
    imgsz: Annotated[int, typer.Option(help="Detector input size.")] = 640,
    device: Annotated[str, typer.Option(help="cpu, 0 (first GPU), ...")] = "cpu",
    classes: Annotated[
        str | None, typer.Option(help="Comma-separated classes to keep, e.g. person,fire.")
    ] = None,
    crowd_min: Annotated[
        int | None, typer.Option(help="Override the whole-frame crowd threshold.")
    ] = None,
    zones: Annotated[bool, typer.Option(help="Use the polygon zones from the config.")] = True,
    max_frames: Annotated[int | None, typer.Option(help="Stop after N frames.")] = None,
    db: DbOpt = Path("outputs/events.db"),
    snapshots: SnapshotOpt = Path("outputs/snapshots"),
    jsonl: JsonlOpt = None,
    webhook: WebhookOpt = None,
) -> None:
    """Run detection + rules on a webcam, video file, RTSP stream or still image."""
    from classroom_guardian.detection import UltralyticsDetector
    from classroom_guardian.events import build_dispatcher
    from classroom_guardian.pipeline import open_source

    cfg = _rules_config(config)
    if crowd_min is not None:
        cfg.crowd.min_persons = crowd_min
    if not zones:
        cfg.crowd.zones = []
    video = open_source(source)
    if video.is_still:
        typer.echo("Still image: time-based persistence is disabled for this run.")
        cfg = cfg.for_still_image()

    keep = [c.strip() for c in classes.split(",")] if classes else None
    detector = UltralyticsDetector(weights, conf=conf, imgsz=imgsz, device=device, classes=keep)
    dispatcher = build_dispatcher(db, jsonl, webhook, snapshots, source=source)
    pipeline = _make_pipeline(detector, cfg, dispatcher, detect_every)
    try:
        summary = pipeline.run(video, save_path=save, show=not headless, max_frames=max_frames)
    finally:
        video.release()
        dispatcher.close()
    _print_summary(summary, db)
    if save:
        typer.echo(f"Annotated output written to {save}")


def _make_pipeline(detector, cfg: GuardianConfig, dispatcher, detect_every: int):
    from classroom_guardian.pipeline import Pipeline
    from classroom_guardian.rules import RuleEngine

    return Pipeline(
        detector=detector,
        engine=RuleEngine.from_config(cfg),
        dispatcher=dispatcher,
        detect_every=detect_every,
        zones=cfg.crowd.zones,
    )


@app.command()
def simulate(
    save: Annotated[Path | None, typer.Option(help="Write the annotated video.")] = None,
    headless: Annotated[bool, typer.Option(help="Do not open a preview window.")] = False,
    frames: Annotated[int, typer.Option(help="Number of frames (10 fps).")] = 150,
    db: DbOpt = Path("outputs/events.db"),
    snapshots: SnapshotOpt = Path("outputs/snapshots"),
) -> None:
    """Offline demo on a SYNTHETIC scene with scripted detections (no model needed)."""
    from classroom_guardian.detection import FakeDetector
    from classroom_guardian.events import build_dispatcher
    from classroom_guardian.pipeline import ArraySource
    from classroom_guardian.simulate import make_scene, scene_config

    scene = make_scene(n_frames=frames)
    cfg = scene_config()
    dispatcher = build_dispatcher(db, None, None, snapshots, source="synthetic-scene")
    pipeline = _make_pipeline(FakeDetector(scene.script), cfg, dispatcher, detect_every=1)
    try:
        summary = pipeline.run(
            ArraySource(scene.frames, scene.fps),
            save_path=save,
            show=not headless,
            output_fps=scene.fps,
        )
    finally:
        dispatcher.close()
    _print_summary(summary, db)
    if save:
        typer.echo(f"Annotated synthetic video written to {save}")


@app.command()
def audio(
    wav: Annotated[Path | None, typer.Option(help="Analyse a WAV file.")] = None,
    mic: Annotated[bool, typer.Option(help="Listen to the default microphone.")] = False,
    seconds: Annotated[float | None, typer.Option(help="Stop the microphone after N s.")] = None,
    threshold: Annotated[float | None, typer.Option(help="Override threshold (dBFS).")] = None,
    config: ConfigOpt = None,
    db: DbOpt = Path("outputs/events.db"),
    jsonl: JsonlOpt = None,
    webhook: WebhookOpt = None,
) -> None:
    """Excessive-noise monitor (RMS level in dBFS over sliding windows)."""
    from classroom_guardian.audio import NoiseMonitor, iter_chunks, iter_microphone, read_wav
    from classroom_guardian.events import build_dispatcher

    if (wav is None) == (not mic):
        raise typer.BadParameter("Use exactly one of --wav FILE or --mic.")
    cfg = _rules_config(config).audio
    if threshold is not None:
        cfg.threshold_dbfs = threshold

    if wav is not None:
        samples, sample_rate = read_wav(wav)
        chunks = iter_chunks(samples, sample_rate)
        label = str(wav)
    else:
        sample_rate = 16000
        chunks = iter_microphone(sample_rate=sample_rate, max_seconds=seconds)
        label = "microphone"

    monitor = NoiseMonitor(cfg, sample_rate)
    dispatcher = build_dispatcher(db, jsonl, webhook, snapshot_dir=None, source=label)
    processed = 0
    start = time.perf_counter()
    try:
        for chunk in chunks:
            processed += len(chunk)
            for alert in monitor.feed(chunk):
                dispatcher.publish(alert)
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    finally:
        dispatcher.close()
    elapsed = time.perf_counter() - start
    duration = processed / sample_rate
    typer.echo(
        f"Analysed {duration:.1f}s of audio in {monitor.windows} windows; "
        f"max level {monitor.max_dbfs:.1f} dBFS; {dispatcher.count} noise alert(s); "
        f"threshold {cfg.threshold_dbfs} dBFS for {cfg.duration_s}s"
    )
    if wav is not None and elapsed > 0:
        typer.echo(f"Processing speed: {duration / elapsed:.0f}x real time")


@app.command()
def augment(
    src: Annotated[Path, typer.Option(help="Dataset with images/ and labels/.")],
    dst: Annotated[Path, typer.Option(help="Output folder.")],
    copies: Annotated[int, typer.Option(help="Augmented copies per image.")] = 3,
    config: Annotated[Path, typer.Option(help="Augmentation YAML.")] = DEFAULT_AUGMENT,
    seed: Annotated[int, typer.Option()] = 0,
    keep_originals: Annotated[bool, typer.Option(help="Copy the originals too.")] = True,
) -> None:
    """Offline bbox-aware augmentation of a YOLO dataset (use on the train split)."""
    from classroom_guardian.augment import augment_dataset, load_augment_config

    report = augment_dataset(
        src,
        dst,
        load_augment_config(config),
        copies=copies,
        seed=seed,
        keep_originals=keep_originals,
    )
    typer.echo(
        f"{report.source_images} source images ({report.source_boxes} boxes) -> "
        f"{report.written_images} images ({report.written_boxes} boxes) in {dst}"
    )


@app.command()
def split(
    src: Annotated[Path, typer.Option(help="Dataset with images/ and labels/.")],
    dst: Annotated[Path, typer.Option(help="Output folder for train/val/test.")],
    ratios: Annotated[str, typer.Option(help="train,val,test")] = "0.8,0.1,0.1",
    seed: Annotated[int, typer.Option()] = 42,
    stratify: Annotated[bool, typer.Option(help="Stratify by rarest class.")] = True,
) -> None:
    """Seeded, stratified train/val/test split (default 80/10/10)."""
    from classroom_guardian.dataset import split_dataset

    parts = tuple(float(x) for x in ratios.split(","))
    counts = split_dataset(src, dst, ratios=parts, seed=seed, stratify=stratify)
    typer.echo(f"Split into {counts} under {dst}")


@app.command()
def merge(
    config: Annotated[Path, typer.Option(help="Merge YAML (see configs/merge.example.yaml).")],
    dst: Annotated[Path, typer.Option(help="Output folder.")],
) -> None:
    """Merge several YOLO datasets into one with a shared class list."""
    from classroom_guardian.dataset import load_merge_config, merge_datasets

    classes, sources = load_merge_config(config)
    report = merge_datasets(sources, dst, classes)
    typer.echo(f"Merged {report.images} images, {report.boxes} boxes into {dst}")
    for name, count in report.dropped_boxes.most_common():
        typer.echo(f"  dropped {count} box(es) of unmapped class {name}")


@app.command()
def events(
    last: Annotated[int, typer.Option(help="How many events.")] = 20,
    event_type: Annotated[str | None, typer.Option("--type", help="Filter by type.")] = None,
    db: DbOpt = Path("outputs/events.db"),
) -> None:
    """Show the most recent events from the SQLite log."""
    from classroom_guardian.events import query_events

    rows = query_events(db, last=last, event_type=event_type)
    if not rows:
        typer.echo("No events.")
        return
    for e in rows:
        snapshot = f"  [{e.snapshot_path}]" if e.snapshot_path else ""
        message = e.details.get("message", "")
        typer.echo(f"#{e.id:<4} {e.ts[:19]}  {e.severity:<6} {e.type:<6} {message}{snapshot}")


@app.command()
def train(
    data: Annotated[Path, typer.Option(help="data.yaml from 'guardian split'.")],
    model: Annotated[str, typer.Option(help="Starting weights.")] = "yolov8n.pt",
    epochs: Annotated[int, typer.Option()] = 50,
    imgsz: Annotated[int, typer.Option()] = 640,
    batch: Annotated[int, typer.Option()] = 16,
    device: Annotated[str | None, typer.Option(help="0 for the first GPU, cpu, ...")] = None,
    name: Annotated[str, typer.Option(help="Run name under runs/train.")] = "guardian",
    online_augment: Annotated[bool, typer.Option(help="Ultralytics online augmentation.")] = True,
) -> None:
    """Train custom YOLO weights (fight/fall/fire/smoke). Needs the 'yolo' extra."""
    from classroom_guardian.train import train as run_training

    best = run_training(
        data,
        model=model,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        name=name,
        online_augment=online_augment,
    )
    typer.echo(f"Best weights: {best}")


if __name__ == "__main__":  # pragma: no cover
    app()
