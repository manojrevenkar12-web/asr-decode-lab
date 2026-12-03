"""Log-mel features, per-utterance normalised."""

from __future__ import annotations

from functools import cache

import numpy as np
import torch

from . import config


@cache
def _mel(n_fft: int, n_mels: int, sr: int) -> torch.Tensor:
    def hz2mel(f: np.ndarray) -> np.ndarray:
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m: np.ndarray) -> np.ndarray:
        return 700 * (10 ** (m / 2595) - 1)

    pts = mel2hz(np.linspace(hz2mel(np.array(20.0)), hz2mel(np.array(sr / 2)), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return torch.from_numpy(fb)


def logmel(wave: np.ndarray) -> torch.Tensor:
    cfg = config.data()
    sr, f = int(cfg["sample_rate"]), cfg["features"]
    win, hop = int(sr * f["win_ms"] / 1000), int(sr * f["hop_ms"] / 1000)
    n_fft = 1 << (win - 1).bit_length()
    x = torch.from_numpy(wave)
    spec = torch.stft(x, n_fft, hop, win, torch.hann_window(win), center=True, return_complex=True).abs() ** 2
    m = torch.log(_mel(n_fft, int(f["n_mels"]), sr) @ spec + 1e-6).T
    return (m - m.mean(0)) / (m.std(0) + 1e-5)


def batch(feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    lens = torch.tensor([len(f) for f in feats])
    out = torch.zeros(len(feats), int(lens.max()), feats[0].shape[1])
    for i, f in enumerate(feats):
        out[i, : len(f)] = f
    return out, lens
