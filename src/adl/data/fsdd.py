"""The Free Spoken Digit Dataset (CC BY-SA 4.0), fetched at a pinned commit and read as audio only:
its scripts are never run."""

from __future__ import annotations

import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import scipy.io.wavfile

from .. import config


def root() -> Path:
    return config.ROOT / str(config.data()["source"]["dir"])


def fetch() -> Path:
    """Clone the dataset at the pinned commit (once)."""
    src, dest = config.data()["source"], root()
    if (dest / "recordings").is_dir():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", str(src["repo"]), str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", str(src["commit"])], check=True)
    return dest


def trim(x: np.ndarray, sr: int, top_db: float = 30.0) -> np.ndarray:
    """Cut leading and trailing silence: frames more than `top_db` below the loudest frame."""
    hop = sr // 100
    n = len(x) // hop
    if n < 3:
        return x
    e = 10 * np.log10(np.maximum((x[: n * hop].reshape(n, hop) ** 2).mean(1), 1e-10))
    keep = np.flatnonzero(e > e.max() - top_db)
    return x[keep[0] * hop : (keep[-1] + 1) * hop]


@cache
def recordings() -> dict[tuple[str, int, int], np.ndarray]:
    """(speaker, digit, take) -> trimmed float32 waveform at the configured rate."""
    out: dict[tuple[str, int, int], np.ndarray] = {}
    sr_want = int(config.data()["sample_rate"])
    for f in sorted((root() / "recordings").glob("*.wav")):
        digit, speaker, take = f.stem.split("_")
        sr, x = scipy.io.wavfile.read(f)
        assert sr == sr_want, f
        y = x.astype(np.float32) / 32768.0
        out[(speaker, int(digit), int(take))] = trim(y, sr)
    return out


def pool(speakers: list[str], takes: str) -> dict[int, list[np.ndarray]]:
    """Recordings per digit. takes: 'train' (FSDD's training takes), 'test' (its test takes) or 'all'."""
    test = set(config.data()["seen_test_takes"])
    out: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    for (s, d, t), x in recordings().items():
        if s in speakers and (takes == "all" or (takes == "test") == (t in test)):
            out[d].append(x)
    return out
