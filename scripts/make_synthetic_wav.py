"""Write a SYNTHETIC test recording for the noise monitor.

20 seconds at 16 kHz: quiet room noise (about -45 dBFS) with two short claps, then a
6-second loud period (noise at about -12 dBFS) from 8 s to 14 s, then quiet again.
With the default rule (-20 dBFS for 2 s) it should raise exactly one alert; the
short claps should not.

Example:
    python scripts/make_synthetic_wav.py --out outputs/synthetic_classroom_noise.wav
    guardian audio --wav outputs/synthetic_classroom_noise.wav
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from classroom_guardian.audio import write_wav

SAMPLE_RATE = 16000


def make_signal(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = 20 * SAMPLE_RATE
    signal = rng.standard_normal(n) * 10 ** (-45 / 20)  # quiet room
    for clap_at in (3.0, 16.5):  # 0.15 s bursts: too short to count as noise
        start = int(clap_at * SAMPLE_RATE)
        signal[start : start + int(0.15 * SAMPLE_RATE)] += rng.standard_normal(
            int(0.15 * SAMPLE_RATE)
        ) * 10 ** (-10 / 20)
    loud = slice(8 * SAMPLE_RATE, 14 * SAMPLE_RATE)
    signal[loud] += rng.standard_normal(6 * SAMPLE_RATE) * 10 ** (-12 / 20)
    return np.clip(signal, -1.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a synthetic noise test WAV.")
    parser.add_argument("--out", type=Path, default=Path("outputs/synthetic_classroom_noise.wav"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    write_wav(args.out, make_signal(args.seed), SAMPLE_RATE)
    print(f"Wrote {args.out} (synthetic, 20 s, {SAMPLE_RATE} Hz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
