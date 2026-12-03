"""A small attention encoder-decoder recogniser with a CTC head.

Encoder: two strided convolutions (4x fewer frames), sinusoidal positions, pre-norm transformer layers.
Decoder: digit tokens, self-attention and cross-attention with grouped-query attention (`kv_heads` key/value
heads shared by `heads` query heads), and an incremental path with a KV cache.
Attention runs either as explicit matmul-softmax-matmul ("manual") or through
torch.nn.functional.scaled_dot_product_attention ("sdpa"), which uses fused flash / memory-efficient kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

BOS, EOS = 10, 11
VOCAB = 12  # digits 0-9, BOS, EOS
CTC_VOCAB = 11  # blank + digits 1..10


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, impl: str) -> torch.Tensor:
    """q (B,H,Tq,d), k/v (B,Hkv,Tk,d), mask broadcastable to (B,1,Tq,Tk), True = may attend."""
    h, hkv = q.shape[1], k.shape[1]
    if hkv != h:
        k = k.repeat_interleave(h // hkv, dim=1)
        v = v.repeat_interleave(h // hkv, dim=1)
    if impl == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, kv_heads: int) -> None:
        super().__init__()
        assert heads % kv_heads == 0
        self.h, self.hkv, self.dh = heads, kv_heads, d // heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * kv_heads * self.dh)
        self.o = nn.Linear(d, d)

    def keys_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        k, v = self.kv(x).view(b, t, 2, self.hkv, self.dh).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, impl: str) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.h, self.dh).transpose(1, 2)
        return self.o(attend(q, k, v, mask, impl).transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, p: float) -> None:
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, heads)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, impl: str) -> torch.Tensor:
        h = self.n1(x)
        k, v = self.att.keys_values(h)
        x = x + self.drop(self.att(h, k, v, mask, impl))
        return x + self.drop(self.ff(self.n2(x)))


@dataclass
class Cache:
    """Per decoder layer: self-attention keys/values so far, and the encoder's keys/values (computed once)."""

    self_k: list[torch.Tensor] = field(default_factory=list)
    self_v: list[torch.Tensor] = field(default_factory=list)
    cross_k: list[torch.Tensor] = field(default_factory=list)
    cross_v: list[torch.Tensor] = field(default_factory=list)

    @property
    def length(self) -> int:
        return self.self_k[0].shape[2] if self.self_k else 0

    def truncate(self, n: int) -> None:
        self.self_k = [k[:, :, :n] for k in self.self_k]
        self.self_v = [v[:, :, :n] for v in self.self_v]

    def bytes_per_token(self) -> int:
        """Self-attention cache growth per generated token per sequence, all layers (keys and values)."""
        return sum(2 * k.shape[1] * k.shape[3] * k.element_size() for k in self.self_k)


class DecoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, kv_heads: int, ff: int, p: float) -> None:
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_att = Attention(d, heads, kv_heads)
        self.cross_att = Attention(d, heads, kv_heads)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)


class Recogniser(nn.Module):
    def __init__(self, n_mels: int, d: int, heads: int, kv_heads: int, enc_layers: int, dec_layers: int, ff: int, p: float, max_tokens: int) -> None:
        super().__init__()
        self.d, self.max_tokens = d, max_tokens
        self.conv = nn.Sequential(nn.Conv2d(1, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU())
        self.proj = nn.Linear(64 * ((n_mels + 3) // 4), d)
        self.enc = nn.ModuleList([EncoderLayer(d, heads, ff, p) for _ in range(enc_layers)])
        self.enc_norm = nn.LayerNorm(d)
        self.ctc = nn.Linear(d, CTC_VOCAB)
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_tokens + 2, d)
        self.dec = nn.ModuleList([DecoderLayer(d, heads, kv_heads, ff, p) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, VOCAB)
        self.impl = "manual"

    def dec_layers(self) -> list[DecoderLayer]:
        return [cast(DecoderLayer, m) for m in self.dec]

    # ---- encoder ----
    @staticmethod
    def out_lengths(lens: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            lens = (lens - 1) // 2 + 1
        return lens

    def encode(self, feats: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Zero every frame past an utterance's end after each convolution. Without this, the first convolution turns
        # padding into ReLU(bias), the second reads it at the last real frames, and a padded batch encodes an
        # utterance differently from batch size 1 (ADR 0006). At batch size 1 there is no padding, so nothing changes.
        x = feats.unsqueeze(1)
        n = lens
        for i in (0, 2):
            x = self.conv[i + 1](self.conv[i](x))
            n = (n - 1) // 2 + 1
            x = x * (torch.arange(x.shape[2])[None, :] < n[:, None])[:, None, :, None]
        b, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
        pos = torch.arange(t, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(t, self.d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        x = x + pe
        olens = self.out_lengths(lens)
        valid = torch.arange(t)[None, :] < olens[:, None]
        mask = valid[:, None, None, :]
        for layer in self.enc:
            x = layer(x, mask, self.impl)
        return self.enc_norm(x), olens

    # ---- decoder ----
    def start(self, memory: torch.Tensor, mem_lens: torch.Tensor) -> tuple[Cache, torch.Tensor]:
        """Encoder keys and values for cross-attention, computed once per utterance."""
        cache = Cache()
        for layer in self.dec_layers():
            k, v = layer.cross_att.keys_values(memory)
            cache.cross_k.append(k)
            cache.cross_v.append(v)
        mem_mask = (torch.arange(memory.shape[1])[None, :] < mem_lens[:, None])[:, None, None, :]
        return cache, mem_mask

    def decode_step(self, tokens: torch.Tensor, cache: Cache, mem_mask: torch.Tensor, use_cache: bool = True) -> torch.Tensor:
        """Feed `tokens` (B, n) that follow the cached prefix; return logits (B, n, VOCAB).
        With use_cache=False the caller passes the whole prefix and nothing is cached (the recompute baseline)."""
        b, n = tokens.shape
        past = cache.length if use_cache else 0
        x = self.emb(tokens) + self.pos(torch.arange(past, past + n))[None]
        causal = torch.ones(n, past + n, dtype=torch.bool).tril(past)[None, None]
        for i, layer in enumerate(self.dec_layers()):
            h = layer.n1(x)
            k, v = layer.self_att.keys_values(h)
            if use_cache:
                if len(cache.self_k) > i:
                    k = torch.cat([cache.self_k[i], k], dim=2)
                    v = torch.cat([cache.self_v[i], v], dim=2)
                    cache.self_k[i], cache.self_v[i] = k, v
                else:
                    cache.self_k.append(k)
                    cache.self_v.append(v)
            x = x + layer.drop(layer.self_att(h, k, v, causal, self.impl))
            x = x + layer.drop(layer.cross_att(layer.n2(x), cache.cross_k[i], cache.cross_v[i], mem_mask, self.impl))
            x = x + layer.drop(layer.ff(layer.n3(x)))
        return self.out(self.dec_norm(x))

    def forward(self, feats: torch.Tensor, lens: torch.Tensor, tokens_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training: teacher-forced decoder logits, CTC log-probs (T, B, V) and encoder lengths."""
        memory, olens = self.encode(feats, lens)
        cache, mem_mask = self.start(memory, olens)
        logits = self.decode_step(tokens_in, cache, mem_mask, use_cache=False)
        ctc = F.log_softmax(self.ctc(memory), dim=-1).transpose(0, 1)
        return logits, ctc, olens


def build(cfg: dict, n_mels: int, kv_heads: int) -> Recogniser:
    return Recogniser(n_mels, int(cfg["d_model"]), int(cfg["heads"]), kv_heads, int(cfg["encoder_layers"]), int(cfg["decoder_layers"]), int(cfg["ff"]), float(cfg["dropout"]), int(cfg["max_tokens"]))
