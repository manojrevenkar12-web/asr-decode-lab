"""Train the two variants, then measure every decoder for transcripts and speed, the batching server under load,
and the training checks. The held-out speaker runs once behind reports/heldout.lock."""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import config
from ..data.fsdd import fetch
from ..data.utterances import build
from ..decode.search import Result, digit_error_rate, greedy, speculative
from ..features import batch as pad_batch
from ..features import logmel
from ..model.net import BOS, Cache, Recogniser
from ..model.net import build as make_model
from ..serve.batcher import simulate
from ..train.trainer import prepare, train, train_ddp

LOCK = "heldout.lock"
MAIN = {"dev": "known speakers, unseen recordings", "heldout": "unseen speaker"}
MODELS = "models"
DDP_TOL = 1e-5  # two ranks add their gradients in a different order than one process does


class HeldOutLocked(RuntimeError):
    pass


def _n_mels() -> int:
    return int(config.data()["features"]["n_mels"])


def _cfg_hash() -> str:
    blob = json.dumps([config.data(), config.model(), config.seeds()["train"]], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _model_path(variant: str) -> Path:
    return config.ROOT / MODELS / f"{variant}-{_cfg_hash()}.pt"


def train_variants() -> dict[str, Any]:
    """Train MHA and GQA on the same data from the same seed; keep the checkpoints out of git."""
    fetch()
    d, m = config.data(), config.model()
    seed = int(config.seeds()["train"])
    data = prepare(build(seed, "train", int(d["utterances"]["train"]), list(d["speakers"]["train"]), "train", True))
    torch.set_num_threads(int(m["train"]["threads"]))
    info = {}
    for name, v in m["variants"].items():
        path = _model_path(name)
        if path.exists():
            continue
        torch.manual_seed(seed)
        net = make_model(m, _n_mels(), int(v["kv_heads"]))
        t0 = time.time()
        ck = train(net, data, m["train"], seed)
        path.parent.mkdir(exist_ok=True)
        torch.save(ck["model"], path)
        info[name] = {"seconds": time.time() - t0, "params": sum(p.numel() for p in net.parameters()), "steps": int(ck["step_total"])}
    if info:
        config.REPORTS.mkdir(exist_ok=True)
        (config.REPORTS / "training.json").write_text(json.dumps({"machine": machine(), "threads": int(m["train"]["threads"]), "variants": info}, indent=1) + "\n", encoding="utf-8")
    return info


def load(variant: str) -> Recogniser:
    m = config.model()
    net = make_model(m, _n_mels(), int(m["variants"][variant]["kv_heads"]))
    net.load_state_dict(torch.load(_model_path(variant)))
    return net.eval()


def eval_sets(split: str) -> dict[str, tuple[list[torch.Tensor], list[list[int]]]]:
    d = config.data()
    n = int(d["utterances"]["eval"])
    out: dict[str, tuple[list[torch.Tensor], list[list[int]]]] = {}
    for seed in config.seeds()[split]:
        if split == "dev":
            sets = {"known speakers, unseen recordings": (list(d["speakers"]["train"]), "test")}
        else:
            sets = {"unseen speaker": (list(d["speakers"]["heldout"]), "all"), "known speakers, unseen recordings": (list(d["speakers"]["train"]), "test")}
        for name, (spk, takes) in sets.items():
            utts = build(seed, f"{split}-{name}", n // len(config.seeds()[split]), spk, takes, False)
            f, r = out.get(name, ([], []))
            out[name] = (f + [logmel(u.wave) for u in utts], r + [u.digits for u in utts])
    return out


@torch.no_grad()
def decode_one(model: Recogniser, feat: torch.Tensor, spec: dict[str, Any]) -> tuple[Result, float]:
    model.impl = str(spec["attention"])
    t0 = time.perf_counter()
    x, lens = pad_batch([feat])
    memory, olens = model.encode(x, lens)
    t1 = time.perf_counter()
    res = speculative(model, memory, olens) if spec["speculative"] else greedy(model, memory, olens, use_cache=bool(spec["kv_cache"]))
    t2 = time.perf_counter()
    res.decoder_ms = 1000 * (t2 - t1)
    return res, 1000 * (t2 - t0)


def ladder(model: Recogniser, feats: list[torch.Tensor], refs: list[list[int]]) -> list[dict[str, Any]]:
    """Every decoder on every utterance at batch size 1, against the plain decoder's transcripts."""
    rows: list[dict[str, Any]] = []
    base: list[list[int]] = []
    for spec in config.serve()["decoders"]:
        for f in feats[:5]:  # warm-up
            decode_one(model, f, spec)
        hyps, ms, dec_ms, passes, acc, drafted = [], [], [], 0, 0, 0
        for f in feats:
            res, t = decode_one(model, f, spec)
            hyps.append(res.digits[0])
            ms.append(t)
            dec_ms.append(res.decoder_ms)
            passes += res.decoder_passes
            acc += res.draft_accepted
            drafted += res.draft_tokens
        if not base:
            base = hyps
        same = sum(a == b for a, b in zip(hyps, base, strict=True)) / len(hyps)
        rows.append({
            "decoder": spec["name"], "label": spec["label"], "identical": same, "der": digit_error_rate(hyps, refs),
            "ms_p50": float(np.median(ms)), "ms_p90": float(np.percentile(ms, 90)), "ms_mean": float(np.mean(ms)), "decoder_ms_mean": float(np.mean(dec_ms)),
            "decoder_passes_per_utt": passes / len(feats), "draft_acceptance": acc / drafted if drafted else None,
        })  # fmt: skip
    model.impl = "manual"
    return rows


@torch.no_grad()
def _generate(model: Recogniser, memory: torch.Tensor, lens: torch.Tensor, n: int, use_cache: bool) -> torch.Tensor:
    """Greedy for exactly n tokens (no stop at EOS): the decoder's cost as a function of output length."""
    cache, mask = model.start(memory, lens)
    seq = torch.full((1, 1), BOS, dtype=torch.long)
    for _ in range(n):
        logits = model.decode_step(seq[:, -1:] if use_cache else seq, cache, mask, use_cache=use_cache)
        seq = torch.cat([seq, logits[:, -1].argmax(-1)[:, None]], dim=1)
    return seq


def length_sweep(variant: str) -> list[dict[str, Any]]:
    """Recompute against a KV cache as the output grows. Digit strings stop after about 6 tokens, where the cache saves
    almost nothing; this measures where it starts to pay. The decoder has the trained model's shape and fresh weights:
    speed does not depend on the weights, and both paths must still write the same tokens."""
    m, sw = config.model(), config.serve()["length_sweep"]
    tokens = [int(t) for t in sw["tokens"]]
    torch.manual_seed(0)
    net = make_model(dict(m, max_tokens=max(tokens), dropout=0.0), _n_mels(), int(m["variants"][variant]["kv_heads"])).eval()
    memory = torch.randn(1, int(sw["memory_frames"]), int(m["d_model"]))
    lens = torch.tensor([memory.shape[1]])
    rows = []
    for n in tokens:
        times: dict[bool, list[float]] = {False: [], True: []}
        outs: dict[bool, torch.Tensor] = {}
        for _ in range(int(sw["repeats"])):
            for use_cache in (False, True):
                t0 = time.perf_counter()
                outs[use_cache] = _generate(net, memory, lens, n, use_cache)
                times[use_cache].append(1000 * (time.perf_counter() - t0))
        rec, cac = float(np.median(times[False])), float(np.median(times[True]))
        rows.append({"tokens": n, "recompute_ms": rec, "cache_ms": cac, "speedup": rec / cac, "same_tokens": bool(torch.equal(outs[False], outs[True]))})
    return rows


def kv_bytes_per_token(model: Recogniser) -> int:
    cache = Cache()
    with torch.no_grad():
        x, lens = pad_batch([torch.zeros(80, _n_mels())])
        memory, olens = model.encode(x, lens)
        cache, mask = model.start(memory, olens)
        model.decode_step(torch.tensor([[10]]), cache, mask)
    return cache.bytes_per_token()


def serving(model: Recogniser, feats: list[torch.Tensor], seed: int) -> list[dict[str, Any]]:
    s = config.serve()
    b = s["batching"]
    model.impl = "sdpa"
    feats = feats[: int(b["requests"])]
    single = [r.digits[0] for r in (greedy(model, *model.encode(*pad_batch([f])), use_cache=True) for f in feats)]
    rows = []
    for rate in b["arrival_rates"]:
        for name, window, mb in (("one at a time", 0.0, 1), ("dynamic batching", float(b["window_ms"]), int(b["max_batch"]))):
            run = simulate(model, feats, float(rate), seed, window, mb)
            same = sum(a == c for a, c in zip(run.transcripts, single, strict=True)) / len(single)
            rows.append({"rate": rate, "policy": name, "identical": same, **run.summary()})
    model.impl = "manual"
    return rows


def training_checks(variant: str) -> dict[str, Any]:
    """On a slice of the training data: stop, save, resume gives the same weights; two DDP ranks against one process."""
    d, m = config.data(), config.model()
    seed = int(config.seeds()["train"])
    data = prepare(build(seed, "train", 256, list(d["speakers"]["train"]), "train", True))
    kv = int(m["variants"][variant]["kv_heads"])
    cfg = dict(m["train"])
    # Dropout off for this check: with it on, each rank rightly draws its own masks for its own half of the batch,
    # which no single process reproduces. Everything else (SpecAugment, order, learning rate, loss) is shared.
    m = dict(m, dropout=0.0)

    def fresh() -> Recogniser:
        torch.manual_seed(seed)
        return make_model(m, _n_mels(), kv)

    full = train(fresh(), data, cfg, seed, epochs=1, stop_after=6)
    half = train(fresh(), data, cfg, seed, epochs=1, stop_after=3)
    rest = train(fresh(), data, cfg, seed, epochs=1, resume=half, stop_after=3)
    same = all(torch.equal(full["model"][k], rest["model"][k]) for k in full["model"])
    init = fresh().state_dict()
    ddp = train_ddp(functools.partial(make_model, m, _n_mels(), kv), init, data, cfg, seed, epochs=1, stop_after=6)
    diff = max(float((ddp[k] - full["model"][k]).abs().max()) for k in full["model"])
    moved = max(float((full["model"][k] - init[k]).abs().max()) for k in full["model"])
    return {"resume_bit_exact": same, "ddp_max_param_diff": diff, "param_update_max": moved, "ddp_tolerance": DDP_TOL, "ddp_matches": diff <= DDP_TOL}


def machine() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "torch": torch.__version__, "threads": torch.get_num_threads(), "python": platform.python_version()}


def gates(res: dict[str, Any]) -> dict[str, Any]:
    g = config.serve()["gates"]
    rows = []
    ladder_rows = res["ladder"]["gqa"][res["main_set"]]
    need = float(g["identical_transcripts"])
    for prev, row in zip(ladder_rows, ladder_rows[1:], strict=False):
        rows.append({"gate": f"{row['label']}: same transcripts as the plain decoder", "value": row["identical"], "limit": f"= {need:.0%}", "pass": row["identical"] >= need})
        if row["decoder"] == "kv_cache":
            # ADR 0005: a cache only pays on longer outputs, so it is gated where it should matter
            at = next(r for r in res["length_sweep"] if r["tokens"] == int(g["kv_cache_tokens"]))
            ok = at["speedup"] > float(g["min_speedup"])
            rows.append({"gate": f"KV cache: faster than recompute at {at['tokens']} generated tokens", "value": at["speedup"], "limit": f"> {g['min_speedup']}x", "pass": ok})
            same = all(r["same_tokens"] for r in res["length_sweep"])
            rows.append({"gate": "KV cache: same tokens as recompute at every length in the sweep", "value": float(same), "limit": "= 100%", "pass": same})
        else:
            speed = prev["ms_mean"] / row["ms_mean"]
            rows.append({"gate": f"{row['label']}: faster than the step before", "value": speed, "limit": f"> {g['min_speedup']}x", "pass": speed > float(g["min_speedup"])})
    total = ladder_rows[0]["ms_mean"] / ladder_rows[-1]["ms_mean"]
    rows.append({"gate": "All optimisations together: faster than the plain decoder", "value": total, "limit": f"> {g['min_total_speedup']}x", "pass": total > float(g["min_total_speedup"])})
    for r in res["serving"]:
        if r["policy"] == "dynamic batching":
            rows.append({"gate": f"Dynamic batching at {r['rate']} req/s: same transcripts as batch size 1", "value": r["identical"], "limit": "= 100%", "pass": r["identical"] >= 1.0})
    q = res["quality"][res["main_set"]]
    inc = q["gqa"] - q["mha"]
    rows.append({"gate": "GQA (1 KV head) against MHA (4): digit error rate increase", "value": inc, "limit": f"≤ {g['gqa_max_der_increase']:.0%}", "pass": inc <= float(g["gqa_max_der_increase"])})
    t = res.get("training")
    if t:
        rows.append({"gate": "Training: stop, save, resume gives bit-identical weights", "value": float(t["resume_bit_exact"]), "limit": "= 1", "pass": bool(t["resume_bit_exact"])})
        rows.append({"gate": "Training: two DDP ranks match one process", "value": t["ddp_max_param_diff"], "limit": f"≤ {t['ddp_tolerance']:.0e}", "pass": bool(t["ddp_matches"])})
    return {"rows": rows, "pass": all(r["pass"] for r in rows)}


def run_split(split: str) -> dict[str, Any]:
    fetch()
    torch.set_num_threads(int(config.serve()["threads"]))
    models = {v: load(v) for v in config.model()["variants"]}
    sets = eval_sets(split)
    quality: dict[str, dict[str, float]] = {}
    lad: dict[str, dict[str, list[dict[str, Any]]]] = {v: {} for v in models}
    for name, (feats, refs) in sets.items():
        quality[name] = {}
        for v, net in models.items():
            rows = ladder(net, feats, refs) if name == MAIN[split] or v == "gqa" else None
            if rows is None:
                with torch.no_grad():
                    hyps = [greedy(net, *net.encode(*pad_batch([f])), use_cache=True).digits[0] for f in feats]
                quality[name][v] = digit_error_rate(hyps, refs)
                continue
            lad[v][name] = rows
            quality[name][v] = rows[0]["der"]
    feats, refs = sets[MAIN[split]]
    examples = []
    with torch.no_grad():
        for f, r in list(zip(feats, refs, strict=True))[:8]:
            one, _ = decode_one(models["gqa"], f, {"attention": "sdpa", "speculative": True, "kv_cache": True})
            examples.append({"reference": r, "heard": one.digits[0], "draft_accepted": one.draft_accepted, "draft_tokens": one.draft_tokens})
    res: dict[str, Any] = {
        "split": split,
        "seeds": config.seeds()[split],
        "machine": machine(),
        "main_set": MAIN[split],
        "utterances": {k: len(v[1]) for k, v in sets.items()},
        "quality": quality,
        "ladder": lad,
        "kv_bytes_per_token": {v: kv_bytes_per_token(n) for v, n in models.items()},
        "params": {v: sum(p.numel() for p in n.parameters()) for v, n in models.items()},
        "serving": serving(models["gqa"], feats, int(config.seeds()[split][0])),
        "length_sweep": length_sweep("gqa"),
        "examples": examples,
    }
    if split == "dev":
        res["training"] = training_checks("gqa")
    res["gates"] = gates(res)
    return res


def write(split: str, res: dict[str, Any]) -> None:
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / f"{split}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def run_heldout_once() -> dict[str, Any]:
    lock = config.REPORTS / LOCK
    if lock.exists():
        raise HeldOutLocked(f"the held-out speaker already ran ({lock.read_text(encoding='utf-8').strip()}); add a new speaker and seeds for a new run")
    res = run_split("heldout")
    write("heldout", res)
    lock.write_text(json.dumps({"ran": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "seeds": res["seeds"]}) + "\n", encoding="utf-8")
    return res
