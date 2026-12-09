"""
FoldX BuildModel mutant modelling.

FoldX is a specialised point-mutation engine: it rebuilds the mutated side chain
and repacks neighbouring side chains on a fixed backbone using its own
empirical force field.  It is closed-source and licensed (free for academics),
so it runs on a lab host.  Produces the `foldx` method directory.

Protocol
  1. RepairPDB on the wild-type chain (FoldX's own recommendation; it fixes
     clashes and bad torsions so that BuildModel's energies are meaningful).
  2. BuildModel with a one-line individual_list specifying the substitution in
     FoldX syntax, <WT><chain><resnum><MUT>, using SEQRES numbering, which is
     what the trimmed structures carry.
  3. FoldX writes the mutant as <base>_1.pdb; that file is normalised into the
     benchmark layout.

Note on numbering: because stage 4 renumbered every chain to SEQRES index and
renamed it to 'A', the FoldX mutation string is simply f"{wt_aa}A{site}{mut_aa}"
with no numbering translation -- which is precisely why that convention was
adopted.

Usage
-----
  python run_foldx.py --foldx /opt/foldx/foldx --rotabase /opt/foldx/rotabase.txt
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1]
ROOT = SRC.parent
DATA = ROOT / "data"

sys.path.insert(0, str(SRC))
from eval import metrics as M                                      # noqa: E402

ONE_TO_THREE = {v: k for k, v in M.THREE_TO_ONE.items()}


def dry_run(args) -> int:
    """Write the mutation strings and check each against the coordinates.

    FoldX silently models the wrong thing if the mutation string's wild-type
    residue does not match the residue actually present at that position, so
    this is checked here rather than discovered after a long run on a lab host.
    """
    df = pd.read_csv(DATA / args.pairs, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    struct_dir = pathlib.Path(args.structures)
    out_dir = pathlib.Path(args.dry_run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = missing = mismatch = 0
    for row in df.itertuples():
        src = struct_dir / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
        if not src.exists():
            missing += 1
            continue
        site = int(row.seq_index) + 1
        chain = M.read_chain(src)
        got = chain.resname(site)
        want = ONE_TO_THREE[row.wt_aa]
        if got != want:
            mismatch += 1
            print(f"[foldx] MISMATCH {row.pair_id}: position {site} holds "
                  f"{got}, the dataset says {want}")
            continue
        (out_dir / f"{row.pair_id}.txt").write_text(
            f"{row.wt_aa}A{site}{row.mut_aa};\n", encoding="utf-8")
        ok += 1
    print(f"[foldx] dry run: {ok} mutation strings written to {out_dir}, "
          f"{mismatch} mismatched, {missing} structures missing")
    return 1 if mismatch else 0


def run_foldx_pair(foldx: str, rotabase: str | None, wt_gz: pathlib.Path,
                   site: int, wt_aa: str, mut_aa: str,
                   workdir: pathlib.Path, repair: bool) -> pathlib.Path:
    pdb = workdir / "wt.pdb"
    with gzip.open(wt_gz, "rt") as fi, pdb.open("w") as fo:
        shutil.copyfileobj(fi, fo)

    env_args = ["--rotabaseLocation", rotabase] if rotabase else []
    base = "wt"

    if repair:
        proc = subprocess.run(
            [foldx, "--command=RepairPDB", f"--pdb={base}.pdb",
             "--output-dir=.", *env_args],
            cwd=workdir, capture_output=True, text=True)
        repaired = workdir / f"{base}_Repair.pdb"
        if proc.returncode == 0 and repaired.exists():
            base = f"{base}_Repair"
        else:
            print(f"[foldx] RepairPDB skipped: {proc.stderr[:200]}")

    (workdir / "individual_list.txt").write_text(
        f"{wt_aa}A{site}{mut_aa};\n", encoding="utf-8")

    proc = subprocess.run(
        [foldx, "--command=BuildModel", f"--pdb={base}.pdb",
         "--mutant-file=individual_list.txt", "--numberOfRuns=1",
         "--output-dir=.", *env_args],
        cwd=workdir, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"BuildModel failed: {proc.stderr[:300]}")

    for cand in (workdir / f"{base}_1.pdb", workdir / f"{base}_1_0.pdb"):
        if cand.exists():
            return cand
    hits = sorted(workdir.glob(f"{base}_1*.pdb"))
    if hits:
        return hits[0]
    raise RuntimeError("BuildModel produced no mutant PDB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--foldx", help="path to the foldx binary")
    ap.add_argument("--rotabase", default=None,
                    help="rotabase.txt path (FoldX 4 and earlier)")
    ap.add_argument("--pairs", default="benchmark_test.tsv")
    ap.add_argument("--structures", default=str(DATA / "structures"))
    ap.add_argument("--method", default="foldx")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="write and validate mutation strings; no FoldX needed")
    ap.add_argument("--dry-run-dir", default="foldx_mutations")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(args)
    if not args.foldx:
        raise SystemExit("--foldx is required unless --dry-run is given")

    df = pd.read_csv(DATA / args.pairs, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    struct_dir = pathlib.Path(args.structures)
    ok = fail = 0
    for row in df.itertuples():
        src = struct_dir / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
        if not src.exists():
            fail += 1
            continue
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            try:
                mutant = run_foldx_pair(
                    args.foldx, args.rotabase, src,
                    int(row.seq_index) + 1, row.wt_aa, row.mut_aa,
                    work, not args.no_repair)
            except Exception as exc:                            # noqa: BLE001
                print(f"[foldx] {row.pair_id} FAILED: {exc}")
                fail += 1
                continue
            cmd = [sys.executable, str(HERE / "normalize_prediction.py"),
                   "--prediction", str(mutant), "--pairs", args.pairs,
                   "--pair-id", row.pair_id, "--method", args.method]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                ok += 1
            else:
                fail += 1
                print(f"[foldx] {row.pair_id} normalise: "
                      f"{proc.stdout}{proc.stderr}")
        if (ok + fail) % 25 == 0:
            print(f"[foldx] {ok} ok / {fail} failed")
    print(f"[foldx] done: {ok} ok, {fail} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
