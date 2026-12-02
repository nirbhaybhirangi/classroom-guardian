"""Excessive-noise monitor for a WAV file or a live microphone.

Noise is measured as the RMS level of short overlapping windows, expressed in dBFS
(decibels relative to digital full scale: 0 dBFS is the loudest possible signal and
quieter audio is negative). An alert fires when the level stays at or above the
threshold for ``duration_s``. dBFS depends on microphone gain, so the threshold has
to be calibrated per room; it is not a calibrated sound pressure level (dB SPL).
"""

from __future__ import annotations

import logging
import math
import queue
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from classroom_guardian.config import AudioConfig
from classroom_guardian.rules import Alert, Cooldown

logger = logging.getLogger(__name__)

SILENCE_DBFS = -120.0


def rms_dbfs(samples: np.ndarray) -> float:
    """RMS level of float samples in [-1, 1], in dBFS (floored at -120 dB)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return SILENCE_DBFS
    rms = math.sqrt(float(np.mean(np.square(x))))
    if rms <= 0.0:
        return SILENCE_DBFS
    return max(SILENCE_DBFS, 20.0 * math.log10(rms))


def to_mono_float(samples: np.ndarray) -> np.ndarray:
    """Convert integer PCM or float audio, mono or multi-channel, to mono float32."""
    x = np.asarray(samples)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min == 0:  # unsigned 8-bit PCM is centred on 128
            x = (x.astype(np.float32) - (info.max + 1) / 2) / ((info.max + 1) / 2)
        else:
            x = x.astype(np.float32) / float(-info.min)
    x = x.astype(np.float32, copy=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x


class NoiseMonitor:
    """Streaming loudness monitor. Feed it chunks of any size with ``feed``."""

    def __init__(self, cfg: AudioConfig, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.window = max(1, round(cfg.window_s * sample_rate))
        self.hop = max(1, round(cfg.hop_s * sample_rate))
        self.cooldown = Cooldown(cfg.cooldown_s)
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0  # absolute sample index of _buffer[0]
        self._loud_since: float | None = None
        self.windows = 0
        self.max_dbfs = SILENCE_DBFS
        self.last_dbfs = SILENCE_DBFS

    def feed(self, chunk: np.ndarray) -> list[Alert]:
        self._buffer = np.concatenate([self._buffer, to_mono_float(chunk)])
        alerts = []
        offset = 0
        while offset + self.window <= len(self._buffer):
            start = self._buffer_start + offset
            level = rms_dbfs(self._buffer[offset : offset + self.window])
            alert = self._update(level, start / self.sample_rate, self.window / self.sample_rate)
            if alert:
                alerts.append(alert)
            offset += self.hop
        self._buffer = self._buffer[offset:]
        self._buffer_start += offset
        return alerts

    def _update(self, level: float, t_start: float, length: float) -> Alert | None:
        self.windows += 1
        self.last_dbfs = level
        self.max_dbfs = max(self.max_dbfs, level)
        t_end = t_start + length
        if level < self.cfg.threshold_dbfs:
            self._loud_since = None
            return None
        if self._loud_since is None:
            self._loud_since = t_start
        held = t_end - self._loud_since
        if held + 1e-9 < self.cfg.duration_s or not self.cooldown.ready("noise", t_end):
            return None
        self.cooldown.trigger("noise", t_end)
        return Alert(
            type="noise",
            severity=self.cfg.severity,
            t=t_end,
            message=f"Noise {level:.1f} dBFS for {held:.1f}s (threshold {self.cfg.threshold_dbfs})",
            details={
                "dbfs": round(level, 2),
                "threshold_dbfs": self.cfg.threshold_dbfs,
                "duration_s": round(held, 2),
            },
        )


def analyze(samples: np.ndarray, sample_rate: int, cfg: AudioConfig) -> list[Alert]:
    """Run a whole in-memory signal through a fresh monitor."""
    return NoiseMonitor(cfg, sample_rate).feed(samples)


# -- sources -----------------------------------------------------------------


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32. Uses ``soundfile`` if installed, else ``wave``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return to_mono_float(data), int(sr)
    with wave.open(str(path), "rb") as wav:
        width = wav.getsampwidth()
        dtypes = {1: np.uint8, 2: np.int16, 4: np.int32}
        if width not in dtypes:
            raise ValueError(f"Unsupported WAV sample width: {width * 8} bit")
        frames = wav.readframes(wav.getnframes())
        data = np.frombuffer(frames, dtype=dtypes[width]).reshape(-1, wav.getnchannels())
        return to_mono_float(data), wav.getframerate()


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono float samples in [-1, 1] as 16-bit PCM using the stdlib."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def iter_chunks(
    samples: np.ndarray, sample_rate: int, chunk_s: float = 0.1
) -> Iterator[np.ndarray]:
    """Split a signal into fixed-size chunks, as a live stream would deliver it."""
    size = max(1, round(chunk_s * sample_rate))
    for start in range(0, len(samples), size):
        yield samples[start : start + size]


def iter_microphone(
    sample_rate: int = 16000,
    chunk_s: float = 0.1,
    device: int | str | None = None,
    max_seconds: float | None = None,
) -> Iterator[np.ndarray]:  # pragma: no cover - needs audio hardware
    """Yield mono float32 chunks from the default (or given) input device."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise ImportError(
            "Microphone input needs the 'audio' extra: pip install -e \".[audio]\""
        ) from exc

    chunks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            logger.warning("Audio input status: %s", status)
        chunks.put(indata.copy())

    blocksize = max(1, round(chunk_s * sample_rate))
    received = 0
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        device=device,
        callback=callback,
    ):
        while max_seconds is None or received < max_seconds * sample_rate:
            chunk = chunks.get()
            received += len(chunk)
            yield to_mono_float(chunk)
