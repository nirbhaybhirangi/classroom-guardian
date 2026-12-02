from pathlib import Path

import cv2
import numpy as np
import yaml
from typer.testing import CliRunner

from classroom_guardian.audio import write_wav
from classroom_guardian.cli import app
from classroom_guardian.config import load_env_file
from classroom_guardian.dataset import write_yolo_labels

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def invoke(*args):
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_simulate_then_events(tmp_path):
    db = tmp_path / "events.db"
    out = invoke("simulate", "--headless", "--db", db, "--snapshots", tmp_path / "snaps")
    assert "crowd: 1 alert(s)" in out
    assert "fall: 1 alert(s)" in out

    listing = invoke("events", "--db", db, "--last", 5)
    assert "fall" in listing and "crowd" in listing
    only_falls = invoke("events", "--db", db, "--type", "fall")
    assert "crowd" not in only_falls


def test_audio_on_synthetic_wav(tmp_path):
    sr = 16000
    t = np.arange(sr * 6) / sr
    quiet = 0.01 * np.random.default_rng(0).standard_normal(sr * 3)
    loud = 0.5 * np.sin(2 * np.pi * 440 * t[: sr * 3])
    wav = tmp_path / "synthetic_noise.wav"
    write_wav(wav, np.concatenate([quiet, loud]), sr)
    out = invoke("audio", "--wav", wav, "--db", tmp_path / "e.db", "--threshold", -20)
    assert "1 noise alert(s)" in out
    assert "Analysed 6.0s" in out


def test_audio_requires_one_source():
    result = runner.invoke(app, ["audio"])
    assert result.exit_code != 0


def test_split_and_augment_commands(tmp_path):
    src = tmp_path / "raw"
    (src / "images").mkdir(parents=True)
    for i in range(20):
        cv2.imwrite(str(src / "images" / f"im{i}.jpg"), np.full((32, 32, 3), i * 10, np.uint8))
        write_yolo_labels(src / "labels" / f"im{i}.txt", [(i % 2, 0.5, 0.5, 0.4, 0.4)])
    out = invoke("split", "--src", src, "--dst", tmp_path / "split", "--seed", 1)
    assert "'train': 16" in out

    out = invoke(
        "augment",
        "--src",
        tmp_path / "split" / "train",
        "--dst",
        tmp_path / "train_aug",
        "--copies",
        2,
        "--config",
        ROOT / "configs" / "augment.yaml",
    )
    assert "16 source images" in out
    assert len(list((tmp_path / "train_aug" / "images").iterdir())) == 48


def test_merge_command(tmp_path):
    src = tmp_path / "fire"
    (src / "train" / "images").mkdir(parents=True)
    cv2.imwrite(str(src / "train" / "images" / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    write_yolo_labels(src / "train" / "labels" / "a.txt", [(0, 0.5, 0.5, 0.2, 0.2)])
    (src / "data.yaml").write_text(yaml.safe_dump({"names": ["Fire"]}))
    cfg = tmp_path / "merge.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "classes": ["person", "fire"],
                "sources": [{"path": str(src), "map": {"Fire": "fire"}}],
            }
        )
    )
    out = invoke("merge", "--config", cfg, "--dst", tmp_path / "merged")
    assert "Merged 1 images, 1 boxes" in out


def test_load_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nGUARDIAN_TEST_A=one\nGUARDIAN_TEST_B='two'\nbadline\n")
    monkeypatch.setenv("GUARDIAN_TEST_B", "already-set")
    monkeypatch.delenv("GUARDIAN_TEST_A", raising=False)
    loaded = load_env_file(env)
    assert loaded == {"GUARDIAN_TEST_A": "one"}
