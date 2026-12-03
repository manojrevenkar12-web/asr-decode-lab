"""adl fetch | train | run dev | run heldout | gate <split> | report"""

from __future__ import annotations

import argparse
import json
import sys

from . import config
from .data.fsdd import fetch
from .lab import report, study


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="adl")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="clone the Free Spoken Digit Dataset at the pinned commit")
    sub.add_parser("train", help="train the MHA and GQA variants (checkpoints in models/, not committed)")
    r = sub.add_parser("run", help="measure every decoder, the server and the training checks")
    r.add_argument("split", choices=["dev", "heldout"])
    g = sub.add_parser("gate", help="print the gates of a committed run; exit 1 if one fails")
    g.add_argument("split", choices=["dev", "heldout"])
    sub.add_parser("report", help="regenerate REPORT.md, the README block and the console data")
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        print(fetch())
        return 0
    if a.cmd == "train":
        print(json.dumps(study.train_variants()))
        return 0
    if a.cmd == "run":
        if a.split == "heldout":
            try:
                res = study.run_heldout_once()
            except study.HeldOutLocked as e:
                print(e, file=sys.stderr)
                return 3
        else:
            res = study.run_split("dev")
            study.write("dev", res)
        print(f"{a.split}: gates {'pass' if res['gates']['pass'] else 'FAIL'}")
        return 0
    if a.cmd == "gate":
        path = config.REPORTS / f"{a.split}.json"
        if not path.exists():
            print(f"no {path.name}", file=sys.stderr)
            return 2
        res = json.loads(path.read_text(encoding="utf-8"))
        for row in res["gates"]["rows"]:
            print(f"{'pass' if row['pass'] else 'FAIL'}  {row['gate']}  {row['value']:.4f}  {row['limit']}")
        return 0 if res["gates"]["pass"] else 1
    for path in report.write_all():
        print(f"wrote {path.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
