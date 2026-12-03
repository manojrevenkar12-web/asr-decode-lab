"""Greedy decoders. They differ only in how fast they are; the study checks that they write the same transcripts.

- recompute: run the decoder over the whole prefix at every step (no cache).
- cached: keep self-attention keys/values; feed one new token per step.
- speculative: take the CTC head's transcript as a draft, check every draft token in one decoder pass, keep the
  longest prefix the decoder agrees with, then continue greedily from there. The check is the decoder's own argmax,
  so the result is the greedy transcript."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model.net import BOS, EOS, Recogniser


@dataclass
class Result:
    digits: list[list[int]]
    decoder_passes: int  # decoder forward calls (a batch counts once)
    draft_accepted: int = 0
    draft_tokens: int = 0
    decoder_ms: float = 0.0  # filled in by the caller that times it


def _finish(seqs: torch.Tensor) -> list[list[int]]:
    out = []
    for row in seqs.tolist():
        digits = []
        for t in row:
            if t == EOS:
                break
            if t < 10:
                digits.append(t)
        out.append(digits)
    return out


@torch.no_grad()
def greedy(model: Recogniser, memory: torch.Tensor, mem_lens: torch.Tensor, use_cache: bool) -> Result:
    b = memory.shape[0]
    cache, mem_mask = model.start(memory, mem_lens)
    seq = torch.full((b, 1), BOS, dtype=torch.long)
    done = torch.zeros(b, dtype=torch.bool)
    passes = 0
    for _ in range(model.max_tokens + 1):
        inp = seq[:, -1:] if use_cache else seq
        logits = model.decode_step(inp, cache, mem_mask, use_cache=use_cache)
        passes += 1
        nxt = logits[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if bool(done.all()):
            break
    return Result(_finish(seq[:, 1:]), passes)


def ctc_draft(model: Recogniser, memory: torch.Tensor, mem_lens: torch.Tensor) -> list[list[int]]:
    """Greedy CTC: best class per frame, collapse repeats, drop blanks (class 0); classes 1..10 are digits 0..9."""
    best = model.ctc(memory).argmax(-1)
    out = []
    for i in range(memory.shape[0]):
        prev, digits = -1, []
        for c in best[i, : int(mem_lens[i])].tolist():
            if c != prev and c != 0:
                digits.append(c - 1)
            prev = c
        out.append(digits[: model.max_tokens])
    return out


@torch.no_grad()
def speculative(model: Recogniser, memory: torch.Tensor, mem_lens: torch.Tensor) -> Result:
    """Batch size 1: speculative decoding is a latency tool."""
    assert memory.shape[0] == 1
    draft = ctc_draft(model, memory, mem_lens)[0]
    cache, mem_mask = model.start(memory, mem_lens)
    tokens = torch.tensor([[BOS, *draft]], dtype=torch.long)
    logits = model.decode_step(tokens, cache, mem_mask)  # one pass checks every draft token and proposes the next
    passes = 1
    pred = logits[0].argmax(-1).tolist()  # pred[i] = decoder's token after tokens[0..i]
    accepted = 0
    while accepted < len(draft) and pred[accepted] == draft[accepted]:
        accepted += 1
    out = draft[:accepted]
    nxt = pred[accepted]
    cache.truncate(accepted + 1)  # keep keys/values for BOS + the accepted draft
    while nxt != EOS and len(out) < model.max_tokens:
        out.append(nxt)
        logits = model.decode_step(torch.tensor([[nxt]]), cache, mem_mask)
        passes += 1
        nxt = int(logits[0, -1].argmax())
    return Result([[d for d in out if d < 10]], passes, accepted, len(draft))


def edit_distance(a: list[int], b: list[int]) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def digit_error_rate(hyps: list[list[int]], refs: list[list[int]]) -> float:
    return sum(edit_distance(h, r) for h, r in zip(hyps, refs, strict=True)) / max(1, sum(len(r) for r in refs))
