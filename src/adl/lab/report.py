"""reports/*.json -> REPORT.md, the README results block and the console data. Never hand-edit them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import config

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _load(split: str) -> dict[str, Any] | None:
    p = config.REPORTS / f"{split}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def ladder_table(rows: list[dict[str, Any]]) -> list[str]:
    base = rows[0]["ms_mean"]
    head = "| Decoder | Same transcript as plain decoder | ms per utterance (mean) | of which decoder | p90 | Speed-up | Decoder passes per utterance | CTC draft tokens accepted |"
    out = [head, "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        acc = "" if r["draft_acceptance"] is None else _pct(r["draft_acceptance"])
        cells = [r["label"], _pct(r["identical"]), f"{r['ms_mean']:.1f}", f"{r['decoder_ms_mean']:.1f}", f"{r['ms_p90']:.1f}", f"{base / r['ms_mean']:.2f}×", f"{r['decoder_passes_per_utt']:.2f}", acc]
        out.append("| " + " | ".join(cells) + " |")
    return out


def sweep_table(rows: list[dict[str, Any]]) -> list[str]:
    out = ["| Generated tokens | Recompute | KV cache | Speed-up | Same tokens |", "|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['tokens']} | {r['recompute_ms']:.1f} ms | {r['cache_ms']:.1f} ms | {r['speedup']:.2f}× | {'yes' if r['same_tokens'] else '**no**'} |")
    return out


def quality_table(res: dict[str, Any]) -> list[str]:
    v = list(next(iter(res["quality"].values())))
    kv = res["kv_bytes_per_token"]
    out = ["| Test set | Utterances | " + " | ".join(f"Digit error rate, {x.upper()}" for x in v) + " |", "|---|---:|" + "---:|" * len(v)]
    for name, q in res["quality"].items():
        out.append(f"| {name} | {res['utterances'][name]} | " + " | ".join(_pct(q[x], 2) for x in v) + " |")
    out += ["", "Decoder KV cache per generated token: " + ", ".join(f"{x.upper()} {kv[x]:,} bytes" for x in v) + "."]
    return out


def serving_table(res: dict[str, Any]) -> list[str]:
    out = ["| Load | Policy | Same transcripts | p50 latency | p99 latency | Throughput | Mean batch |", "|---:|---|---:|---:|---:|---:|---:|"]
    for r in res["serving"]:
        out.append(f"| {r['rate']} req/s | {r['policy']} | {_pct(r['identical'])} | {r['p50_ms']:.0f} ms | {r['p99_ms']:.0f} ms | {r['throughput_rps']:.0f} req/s | {r['mean_batch']:.1f} |")
    return out


def gate_table(res: dict[str, Any]) -> list[str]:
    out = ["| Gate | Value | Limit | |", "|---|---:|---|---|"]
    for r in res["gates"]["rows"]:
        v, g = r["value"], r["gate"]
        if "faster" in g:
            val = f"{v:.2f}×"
        elif "increase" in g:
            val = f"{100 * v:+.2f} pts"
        elif "DDP" in g:
            val = f"{v:.1e}"
        elif "bit-identical" in g:
            val = "yes" if v else "no"
        else:
            val = _pct(v)
        out.append(f"| {r['gate']} | {val} | {r['limit']} | {'pass' if r['pass'] else '**fail**'} |")
    return out


def headline(res: dict[str, Any]) -> list[str]:
    main = res["main_set"]
    rows = res["ladder"]["gqa"][main]
    first, last = rows[0], rows[-1]
    q = res["quality"][main]
    kv = res["kv_bytes_per_token"]
    out = [
        f"- Fastest decoder: **{last['ms_mean']:.1f} ms** per utterance against {first['ms_mean']:.1f} ms for the plain decoder ({first['ms_mean'] / last['ms_mean']:.1f}× faster), "
        f"same transcript on **{_pct(last['identical'])}** of {res['utterances'][main]} utterances ({main}).",
        f"- Digit error rate ({main}): GQA **{_pct(q['gqa'], 2)}**, MHA {_pct(q['mha'], 2)}; the GQA decoder caches {kv['gqa']:,} bytes per token against {kv['mha']:,}.",
    ]
    dyn = [r for r in res["serving"] if r["policy"] == "dynamic batching"]
    one = [r for r in res["serving"] if r["policy"] == "one at a time"]
    if dyn and one:
        hi_d, hi_o = dyn[-1], one[-1]
        out.append(f"- At {hi_d['rate']} requests/s, dynamic batching: p99 **{hi_d['p99_ms']:.0f} ms** against {hi_o['p99_ms']:.0f} ms one at a time.")
    return out


def _section(res: dict[str, Any], title: str) -> list[str]:
    m = res["machine"]
    where = f"Seeds {', '.join(map(str, res['seeds']))}. {m['cpu']}, torch {m['torch']}, {m['threads']} thread, Python {m['python']}."
    lines = [f"### {title}", "", where, "", *headline(res), "", *gate_table(res), ""]
    lines += ["#### Quality", "", *quality_table(res), ""]
    lines += [f"#### Decoders at batch size 1 (GQA model, {res['main_set']})", "", *ladder_table(res["ladder"]["gqa"][res["main_set"]]), ""]
    if "length_sweep" in res:
        lines += ["#### Where a KV cache starts to pay (decoder of the GQA model's shape, fresh weights, 100 encoder frames, median of 5)", "", *sweep_table(res["length_sweep"]), ""]
    lines += ["#### Serving under load (GQA model, fused attention, KV cache)", "", *serving_table(res), ""]
    return lines


def markdown() -> str:
    dev, ho = _load("dev"), _load("heldout")
    if dev is None:
        return "No results yet: run `adl train` and `adl run dev`.\n"
    out = ["## Results (generated by `adl report`)", ""]
    out += _section(ho, "Held-out speaker, run once") if ho else ["The held-out speaker has not run yet.", ""]
    out += _section(dev, "Development")
    t = dev.get("training")
    if t:
        out += ["#### Training", "", f"- Stop after 3 steps, save, resume, finish: weights {'bit-identical' if t['resume_bit_exact'] else 'different'} to an uninterrupted run.",
                f"- Two DDP ranks (gloo), each with half of every batch, against one process with the whole batch, 6 steps, dropout off: "
                f"largest weight difference {t['ddp_max_param_diff']:.1e}, against weights that moved up to {t['param_update_max']:.1e} "
                f"(tolerance {t['ddp_tolerance']:.0e}; {'met' if t['ddp_matches'] else 'NOT met'}).", ""]  # fmt: skip
    return "\n".join(out)


def write_all() -> list[Path]:
    md = markdown()
    rep = config.ROOT / "REPORT.md"
    rep.write_text("# ASR decode lab report\n\nGenerated by `adl report` from `reports/*.json`. Do not edit by hand.\n\n" + md, encoding="utf-8")
    written = [rep]
    readme = config.ROOT / "README.md"
    if readme.exists():
        s = readme.read_text(encoding="utf-8")
        if START in s and END in s:
            readme.write_text(s[: s.index(START) + len(START)] + "\n" + md + "\n" + s[s.index(END) :], encoding="utf-8")
            written.append(readme)
    if (config.ROOT / "web").exists():
        d = config.ROOT / "web" / "public" / "data"
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.json").write_text(json.dumps({"dev": _load("dev"), "heldout": _load("heldout"), "gates": config.serve()["gates"]}) + "\n", encoding="utf-8")
        written.append(d / "report.json")
    return written
