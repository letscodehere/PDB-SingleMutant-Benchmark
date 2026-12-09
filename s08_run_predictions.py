"""
Stage 8 -- Run the CPU-feasible prediction methods.

Predictions are written to a fixed directory layout

    results/predictions/<method>/<pair_id>.pdb.gz

with residues numbered by SEQRES index, exactly like the experimental
structures.  Any external method -- AlphaFold 3, MODELLER, FoldX, an MD
protocol -- only has to deposit files in that layout to be scored by stage 9
with no change to the evaluation code.  `src/methods/external/` holds runner
scripts that produce exactly this layout on a GPU/licensed host.

Input to every method is the wild-type structure plus the mutation; the
experimental mutant structure is never read here.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

SRC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "methods"))

from eval import metrics as M                                   # noqa: E402
from methods import local_methods as LM                         # noqa: E402

ROOT = SRC.parent
DATA = ROOT / "data"
STRUCT = DATA / "structures"
PRED = ROOT / "results" / "predictions"

_LIB: LM.RotamerLibrary | None = None


def library() -> LM.RotamerLibrary:
    global _LIB
    if _LIB is None:
        _LIB = LM.RotamerLibrary(DATA / "rotamer_library.npz")
    return _LIB


def run_one(task: dict) -> dict:
    pair_id = task["pair_id"]
    wt_path = STRUCT / f"{task['wt_entry']}_{task['wt_chain']}.pdb.gz"
    site = int(task["seq_index"]) + 1
    target_aa = task["mut_aa"]
    rec = {"pair_id": pair_id, "status": "ok", "timings": {}}

    try:
        wt = M.read_chain(wt_path)
    except Exception as exc:                                    # noqa: BLE001
        return {"pair_id": pair_id, "status": f"read_error:{exc}", "timings": {}}

    lib = library()
    experimental: M.Chain | None = None
    for name in task["methods"]:
        out_path = PRED / name / f"{pair_id}.pdb.gz"
        if out_path.exists() and not task["overwrite"]:
            rec["timings"][name] = None
            continue
        t0 = time.perf_counter()
        try:
            if name in LM.ORACLES:
                if experimental is None:
                    experimental = M.read_chain(
                        STRUCT / f"{task['mut_entry']}_{task['mut_chain']}.pdb.gz")
                pred = LM.ORACLES[name](wt, site, target_aa, lib, experimental)
            else:
                pred = LM.METHODS[name](wt, site, target_aa, lib)
            M.write_chain(pred, out_path)
            rec["timings"][name] = round(time.perf_counter() - t0, 4)
        except Exception as exc:                                # noqa: BLE001
            rec["status"] = f"{name}_failed:{type(exc).__name__}:{exc}"
            rec["timings"][name] = None
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="benchmark_test.tsv")
    ap.add_argument("--methods", default=",".join(LM.METHODS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--with-oracles", action="store_true",
                    help="also run the diagnostic oracles (they read the "
                         "experimental mutant and are upper bounds, not "
                         "predictions)")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    if args.with_oracles:
        methods += [m for m in LM.ORACLES if m not in methods]
    allowed = set(LM.METHODS) | set(LM.ORACLES)
    unknown = [m for m in methods if m not in allowed]
    if unknown:
        print(f"[s08] unknown methods: {unknown}")
        return 2

    df = pd.read_csv(DATA / args.pairs, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    tasks = []
    for r in df.to_dict("records"):
        tasks.append({**{k: r[k] for k in
                         ("pair_id", "wt_entry", "wt_chain", "seq_index",
                          "mut_aa", "mut_entry", "mut_chain")},
                      "methods": methods, "overwrite": args.overwrite})
    print(f"[s08] {len(tasks)} pairs x {len(methods)} methods "
          f"on {args.workers} workers")
    for m in methods:
        (PRED / m).mkdir(parents=True, exist_ok=True)

    done = 0
    t0 = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(run_one, tasks, chunksize=4):
            records.append(rec)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[s08] {done}/{len(tasks)} "
                      f"({done/max(time.time()-t0,1e-9):.1f} pairs/s)")

    bad = [r for r in records if r["status"] != "ok"]
    print(f"[s08] complete, {len(bad)} failures")
    for r in bad[:10]:
        print("   ", r["pair_id"], r["status"])

    # per-method mean wall-clock cost, for the runtime column of the results table
    cost: dict[str, list[float]] = {m: [] for m in methods}
    for r in records:
        for m, t in r["timings"].items():
            if t is not None:
                cost[m].append(t)
    summary = {m: {"n": len(v),
                   "mean_seconds_per_pair": round(sum(v)/len(v), 4) if v else None}
               for m, v in cost.items()}
    (ROOT / "results" / "runtime_local_methods.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("[s08] runtime:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
