import math

import numpy as np
import pytest

from classroom_guardian.audio import (
    SILENCE_DBFS,
    NoiseMonitor,
    analyze,
    iter_chunks,
    read_wav,
    rms_dbfs,
    to_mono_float,
    write_wav,
)
from classroom_guardian.config import AudioConfig

SR = 16000


def sine(amplitude, seconds, freq=440.0, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def white_noise(rms, seconds, seed=0, sr=SR):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * sr)) * rms).astype(np.float32)


def cfg(**overrides):
    base = dict(threshold_dbfs=-20.0, duration_s=2.0, window_s=0.5, hop_s=0.25, cooldown_s=30)
    base.update(overrides)
    return AudioConfig(**base)


def test_full_scale_sine_is_minus_3_dbfs():
    # RMS of a sine with peak A is A / sqrt(2).
    assert rms_dbfs(sine(1.0, 1.0)) == pytest.approx(-3.0103, abs=0.01)
    assert rms_dbfs(sine(0.5, 1.0)) == pytest.approx(-9.0309, abs=0.01)


def test_dc_and_silence():
    assert rms_dbfs(np.full(100, 0.1)) == pytest.approx(-20.0)
    assert rms_dbfs(np.zeros(100)) == SILENCE_DBFS
    assert rms_dbfs(np.array([])) == SILENCE_DBFS


def test_white_noise_level_matches_its_rms():
    assert rms_dbfs(white_noise(0.01, 2.0)) == pytest.approx(-40.0, abs=0.2)


def test_to_mono_float_handles_int16_uint8_and_stereo():
    assert to_mono_float(np.array([-32768, 0, 16384], dtype=np.int16)).tolist() == [-1.0, 0.0, 0.5]
    assert to_mono_float(np.array([0, 128, 255], dtype=np.uint8))[1] == 0.0
    stereo = np.array([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    assert to_mono_float(stereo).tolist() == [0.5, 0.5]


def test_loud_sound_triggers_after_duration():
    quiet = white_noise(0.01, 3.0)  # about -40 dBFS
    loud = sine(0.5, 4.0)  # about -9 dBFS
    alerts = analyze(np.concatenate([quiet, loud]), SR, cfg())
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.type == "noise"
    # Loud audio starts at 3.0 s. The window [2.75, 3.25] is half loud and already
    # above -20 dBFS, so the loud period counts from 2.75 s and fires at 4.75 s.
    assert alert.t == pytest.approx(4.75)
    assert alert.details["dbfs"] == pytest.approx(-9.03, abs=0.05)


def test_short_burst_does_not_trigger():
    signal = np.concatenate([white_noise(0.01, 2.0), sine(0.5, 1.0), white_noise(0.01, 3.0)])
    assert analyze(signal, SR, cfg()) == []


def test_quiet_room_never_triggers():
    assert analyze(white_noise(0.01, 10.0), SR, cfg()) == []


def test_cooldown_repeats_alert_during_long_noise():
    alerts = analyze(sine(0.5, 12.0), SR, cfg(cooldown_s=5.0))
    assert [round(a.t, 2) for a in alerts] == [2.0, 7.0, 12.0]


def test_streaming_in_chunks_matches_one_shot():
    signal = np.concatenate([white_noise(0.01, 3.0), sine(0.5, 4.0)])
    monitor = NoiseMonitor(cfg(), SR)
    streamed = []
    for chunk in iter_chunks(signal, SR, chunk_s=0.037):  # odd size on purpose
        streamed.extend(monitor.feed(chunk))
    one_shot = analyze(signal, SR, cfg())
    assert [a.t for a in streamed] == pytest.approx([a.t for a in one_shot])
    assert monitor.max_dbfs == pytest.approx(-9.03, abs=0.05)
    assert monitor.windows == math.floor((len(signal) - 8000) / 4000) + 1


def test_invalid_sample_rate():
    with pytest.raises(ValueError):
        NoiseMonitor(cfg(), 0)


def test_wav_round_trip(tmp_path):
    path = tmp_path / "synthetic_tone.wav"
    signal = sine(0.5, 1.0)
    write_wav(path, signal, SR)
    samples, sr = read_wav(path)
    assert sr == SR
    assert len(samples) == len(signal)
    assert rms_dbfs(samples) == pytest.approx(rms_dbfs(signal), abs=0.01)


def test_wav_reader_without_soundfile(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "soundfile":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    path = tmp_path / "synthetic_tone.wav"
    write_wav(path, sine(0.25, 0.5), SR)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    samples, sr = read_wav(path)
    assert sr == SR
    assert rms_dbfs(samples) == pytest.approx(-15.05, abs=0.05)


def test_missing_wav():
    with pytest.raises(FileNotFoundError):
        read_wav("does-not-exist.wav")
