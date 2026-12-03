"""Digit strings read aloud, like a phone or card number: 3 to 8 recordings of one speaker joined with
short pauses and background noise. Every draw is keyed by (seed, split, index)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from .. import config
from .fsdd import pool


def rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest(), "little"))


@dataclass
class Utterance:
    wave: np.ndarray
    digits: list[int]


def _speed(x: np.ndarray, factor: float) -> np.ndarray:
    up = int(round(100 / factor))
    return resample_poly(x, up, 100).astype(np.float32)


def build(seed: int, split: str, n: int, speakers: list[str], takes: str, augment: bool) -> list[Utterance]:
    cfg = config.data()
    u, sr = cfg["utterances"], int(cfg["sample_rate"])
    by_speaker = {s: pool([s], takes) for s in speakers}
    out = []
    for i in range(n):
        g = rng(seed, split, i)
        s = speakers[int(g.integers(0, len(speakers)))]
        k = int(g.integers(u["digits"][0], u["digits"][1] + 1))
        digits = [int(d) for d in g.integers(0, 10, k)]
        parts: list[np.ndarray] = []
        speed = float(g.uniform(*u["speed"])) if augment else 1.0
        for d in digits:
            recs = by_speaker[s][d]
            x = recs[int(g.integers(0, len(recs)))]
            if augment:
                x = _speed(x, speed)
            gap = int(sr * g.uniform(*u["gap_ms"]) / 1000)
            parts += [np.zeros(gap, np.float32), x * float(g.uniform(0.7, 1.3))]
        parts.append(np.zeros(int(sr * g.uniform(*u["gap_ms"]) / 1000), np.float32))
        w = np.concatenate(parts)
        snr = float(g.uniform(*u["snr_db"]))
        p = float(np.mean(w**2)) + 1e-9
        w = w + g.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(w)).astype(np.float32)
        out.append(Utterance(w.astype(np.float32), digits))
    return out
