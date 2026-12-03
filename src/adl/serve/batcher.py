"""Dynamic batching, simulated on a virtual clock with real compute. Requests arrive at random; the server takes
whatever is queued when it is free, waits up to `window_ms` for more (at most `max_batch`), and runs one padded
batch. Compute time is measured, not assumed."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from ..decode.search import greedy
from ..features import batch as pad_batch
from ..model.net import Recogniser


@dataclass
class ServeRun:
    latencies_ms: list[float]
    batch_sizes: list[int]
    transcripts: list[list[int]]
    makespan_s: float

    def summary(self) -> dict[str, float]:
        lat = np.array(self.latencies_ms)
        return {
            "p50_ms": float(np.percentile(lat, 50)),
            "p99_ms": float(np.percentile(lat, 99)),
            "throughput_rps": len(lat) / self.makespan_s,
            "mean_batch": float(np.mean(self.batch_sizes)),
        }


@torch.no_grad()
def run_batch(model: Recogniser, feats: list[torch.Tensor]) -> list[list[int]]:
    x, lens = pad_batch(feats)
    memory, olens = model.encode(x, lens)
    return greedy(model, memory, olens, use_cache=True).digits


def simulate(model: Recogniser, feats: list[torch.Tensor], rate: float, seed: int, window_ms: float, max_batch: int) -> ServeRun:
    g = np.random.default_rng(seed)
    arrivals = np.cumsum(g.exponential(1.0 / rate, len(feats)))
    out: list[list[int]] = [[] for _ in feats]
    lat = [0.0] * len(feats)
    sizes: list[int] = []
    free_at, i = 0.0, 0
    while i < len(feats):
        start = max(free_at, arrivals[i])
        if max_batch > 1:
            deadline = arrivals[i] + window_ms / 1000.0
            j = i
            while j < len(feats) and j - i < max_batch and arrivals[j] <= max(start, deadline):
                j += 1
            start = max(start, arrivals[j - 1] if j - i == max_batch else deadline)  # full: go now; else wait out the window
        else:
            j = i + 1
        t0 = time.perf_counter()
        res = run_batch(model, feats[i:j])
        dur = time.perf_counter() - t0
        for k, r in enumerate(res):
            out[i + k] = r
            lat[i + k] = 1000.0 * (start + dur - arrivals[i + k])
        sizes.append(j - i)
        free_at = start + dur
        i = j
    return ServeRun(lat, sizes, out, float(free_at - arrivals[0]))
