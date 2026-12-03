"""Deterministic training with a joint CTC + attention loss, exact resume, and data-parallel training over gloo."""

from __future__ import annotations

import os
import socket
import tempfile
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from ..data.utterances import Utterance
from ..features import batch as pad_batch
from ..features import logmel
from ..model.net import BOS, EOS, Recogniser


@dataclass
class Prepared:
    feats: list[torch.Tensor]
    digits: list[list[int]]


def prepare(utts: list[Utterance]) -> Prepared:
    return Prepared([logmel(u.wave) for u in utts], [u.digits for u in utts])


def _spec_augment(x: torch.Tensor, g: torch.Generator, cfg: dict[str, Any]) -> torch.Tensor:
    x = x.clone()
    t, f = x.shape
    for _ in range(int(cfg["freq_masks"])):
        w = int(torch.randint(0, int(cfg["freq_width"]) + 1, (1,), generator=g))
        s = int(torch.randint(0, max(1, f - w), (1,), generator=g))
        x[:, s : s + w] = 0
    for _ in range(int(cfg["time_masks"])):
        w = int(torch.randint(0, int(cfg["time_width"]) + 1, (1,), generator=g))
        s = int(torch.randint(0, max(1, t - w), (1,), generator=g))
        x[s : s + w] = 0
    return x


def make_batch(data: Prepared, idx: list[int], aug_seeds: list[int] | None, aug: dict[str, Any] | None) -> dict[str, torch.Tensor]:
    """aug_seeds: one seed per utterance, from its position in the global batch, so every rank augments alike."""
    feats = [data.feats[i] for i in idx]
    if aug_seeds is not None and aug is not None:
        feats = [_spec_augment(f, torch.Generator().manual_seed(sd), aug) for f, sd in zip(feats, aug_seeds, strict=True)]
    x, lens = pad_batch(feats)
    digs = [data.digits[i] for i in idx]
    n = max(len(d) for d in digs) + 1
    tin = torch.full((len(idx), n), EOS, dtype=torch.long)
    tout = torch.full((len(idx), n), -100, dtype=torch.long)
    for j, d in enumerate(digs):
        tin[j, : len(d) + 1] = torch.tensor([BOS, *d])
        tout[j, : len(d) + 1] = torch.tensor([*d, EOS])
    ctc_t = torch.tensor([c + 1 for d in digs for c in d], dtype=torch.long)
    ctc_l = torch.tensor([len(d) for d in digs], dtype=torch.long)
    return {"x": x, "lens": lens, "tin": tin, "tout": tout, "ctc_t": ctc_t, "ctc_l": ctc_l}


def loss_fn(model: Recogniser, b: dict[str, torch.Tensor], ctc_weight: float, norm: tuple[int, int] | None = None) -> torch.Tensor:
    """Sums over this batch, divided by the counts of the whole global batch (tokens, utterances). Each rank's loss is
    then its share of the full-batch loss, so summing gradients across ranks gives the single-process gradient."""
    tokens, utts = norm if norm is not None else (int((b["tout"] != -100).sum()), int(b["x"].shape[0]))
    logits, ctc, olens = model(b["x"], b["lens"], b["tin"])
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b["tout"].reshape(-1), ignore_index=-100, label_smoothing=0.1, reduction="sum") / tokens
    per = F.ctc_loss(ctc, b["ctc_t"], olens, b["ctc_l"], blank=0, zero_infinity=True, reduction="none")
    ctc_loss = (per / b["ctc_l"].clamp(min=1)).sum() / utts
    return (1 - ctc_weight) * ce + ctc_weight * ctc_loss


def _lr(step: int, base: float, warmup: int) -> float:
    return base * min(1.0, (step + 1) / warmup) * min(1.0, (warmup / max(step + 1, 1)) ** 0.5)


def train(
    model: Recogniser,
    data: Prepared,
    cfg: dict[str, Any],
    seed: int,
    epochs: int | None = None,
    resume: dict[str, Any] | None = None,
    stop_after: int | None = None,
    shard: tuple[int, int] = (0, 1),
    sync: Any = None,
) -> dict[str, Any]:
    """Returns the final checkpoint. Batch order and augmentation are seeded per epoch, so a resumed run
    replays exactly what an uninterrupted one would. shard=(rank, world) trains on this rank's slice of each batch."""
    torch.use_deterministic_algorithms(True)
    epochs = int(cfg["epochs"]) if epochs is None else epochs
    bs, warm, cw = int(cfg["batch"]), int(cfg["warmup_steps"]), float(cfg["ctc_weight"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=0.01)
    start_epoch, start_step, step_total, steps = 0, 0, 0, 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        start_epoch, start_step, step_total = int(resume["epoch"]), int(resume["step"]), int(resume["step_total"])
    rank, world = shard
    n = len(data.feats)
    model.train()
    for epoch in range(start_epoch, epochs):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch)).tolist()
        n_steps = n // bs
        for step in range(start_step if epoch == start_epoch else 0, n_steps):
            idx = order[step * bs : (step + 1) * bs]
            base = seed * 10**6 + epoch * 10**4 + step
            pos = list(range(len(idx)))
            if world > 1:
                part = bs // world
                pos = pos[rank * part : (rank + 1) * part]
            b = make_batch(data, [idx[j] for j in pos], [base * 100 + j for j in pos], cfg["spec_augment"])
            norm = (sum(len(data.digits[i]) + 1 for i in idx), len(idx))
            for pg in opt.param_groups:
                pg["lr"] = _lr(step_total, float(cfg["lr"]), warm)
            torch.manual_seed(base * world + rank)  # dropout masks depend on the step, so a resumed run draws the same ones
            loss = loss_fn(model, b, cw, norm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if sync is not None:
                sync()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            steps += 1
            step_total += 1
            if stop_after is not None and steps >= stop_after:
                nxt = (epoch, step + 1) if step + 1 < n_steps else (epoch + 1, 0)
                return {"model": {k: v.clone() for k, v in model.state_dict().items()}, "opt": opt.state_dict(), "epoch": nxt[0], "step": nxt[1], "step_total": step_total}
    model.eval()
    return {"model": {k: v.clone() for k, v in model.state_dict().items()}, "opt": opt.state_dict(), "epoch": epochs, "step": 0, "step_total": step_total}


# ---- data parallel over gloo (CPU) ----


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker(rank: int, world: int, port: int, path: str, args: dict[str, Any]) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.manual_seed(args["init_seed"])
    model: Recogniser = args["factory"]()
    model.load_state_dict(args["init"])

    def sync() -> None:
        # each rank's loss is already its share of the global-batch loss, so the gradients add up
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad)

    ck = train(model, args["data"], args["cfg"], args["seed"], epochs=args["epochs"], shard=(rank, world), sync=sync, stop_after=args["stop_after"])
    if rank == 0:
        torch.save(ck["model"], path)
    dist.destroy_process_group()


def train_ddp(factory: Any, init: dict[str, torch.Tensor], data: Prepared, cfg: dict[str, Any], seed: int, epochs: int, stop_after: int | None, world: int = 2) -> dict[str, torch.Tensor]:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ddp.pt")
        args = {"factory": factory, "init": init, "init_seed": seed, "data": data, "cfg": cfg, "seed": seed, "epochs": epochs, "stop_after": stop_after}
        mp.spawn(_worker, args=(world, _free_port(), path, args), nprocs=world, join=True)
        return torch.load(path)
