"""
MODELLER-based mutant modelling.

Requires MODELLER (academic licence key, `conda install -c salilab modeller`),
which is why this runs on a lab host rather than in the environment where the
dataset was built.

Protocol (the standard MODELLER point-mutation recipe):
  1. read the wild-type structure as the template
  2. select the residue at the mutation site and reassign its type
  3. generate topology/coordinates for the new side chain
  4. restrain everything outside the mutated residue's environment, then
     conjugate-gradient minimise and run a short simulated-annealing MD on the
     mutated residue and its surroundings
  5. write the result and normalise it into the benchmark layout

Two variants are produced, matching the two reasonable ways to use MODELLER:
  modeller_sc   only the mutated side chain is free to move (backbone fixed)
  modeller_env  the mutated residue and all residues within 6 A are free

Usage
-----
  python run_modeller.py --pairs ../../../data/benchmark_test.tsv \
      --structures ../../../data/structures --variant modeller_sc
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

sys.path.insert(0, str(SRC))
from eval import metrics as M                                      # noqa: E402

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}


def dry_run(pairs: pathlib.Path, struct_dir: pathlib.Path, limit: int) -> int:
    """Check every MODELLER selection string against the coordinates.

    MODELLER addresses the mutation site as "<resnum>:A".  If that position
    does not hold the residue the dataset says it does, MODELLER will happily
    mutate the wrong residue, so the check is done here rather than after a
    long run on a licensed host.
    """
    df = pd.read_csv(pairs, sep="\t")
    if limit:
        df = df.head(limit)
    ok = missing = mismatch = 0
    for row in df.itertuples():
        src = struct_dir / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
        if not src.exists():
            missing += 1
            continue
        site = int(row.seq_index) + 1
        got = M.read_chain(src).resname(site)
        want = ONE_TO_THREE[row.wt_aa]
        if got != want:
            mismatch += 1
            print(f"[modeller] MISMATCH {row.pair_id}: selection "
                  f"'{site}:A' holds {got}, the dataset says {want}")
            continue
        ok += 1
    print(f"[modeller] dry run: {ok} selections valid, {mismatch} mismatched, "
          f"{missing} structures missing")
    return 1 if mismatch else 0


def mutate(pdb_in: pathlib.Path, pdb_out: pathlib.Path, site: int,
           target_three: str, free_radius: float | None) -> None:
    """Run the MODELLER mutation protocol on a single-chain PDB."""
    from modeller import Environ, Selection, log
    from modeller.scripts import complete_pdb
    from modeller.optimizers import ConjugateGradients, MolecularDynamics

    log.none()
    env = Environ(rand_seed=-49837)
    env.io.hetatm = False
    env.io.water = False
    env.libs.topology.read(file="$(LIB)/top_heav.lib")
    env.libs.parameters.read(file="$(LIB)/par.lib")
    env.edat.dynamic_sphere = True

    mdl = complete_pdb(env, str(pdb_in))
    mdl.chains[0].name = "A"

    target = Selection(mdl.residues[f"{site}:A"])
    target.mutate(residue_type=target_three)
    mdl.generate_topology(target)
    mdl.transfer_xyz(mdl, cluster_cut=-1.0)
    mdl.build(initialize_xyz=False, build_method="INTERNAL_COORDINATES")

    if free_radius is None:
        free = Selection(mdl.residues[f"{site}:A"]).only_sidechain()
    else:
        free = (Selection(mdl.residues[f"{site}:A"])
                .select_sphere(free_radius))

    mdl.restraints.unpick_all()
    mdl.restraints.pick(free)
    free.energy()

    cg = ConjugateGradients()
    cg.optimize(free, max_iterations=300)
    md = MolecularDynamics(md_return="FINAL")
    md.optimize(free, temperature=300.0, max_iterations=200)
    cg.optimize(free, max_iterations=300)

    mdl.write(file=str(pdb_out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "data" / "benchmark_test.tsv"))
    ap.add_argument("--structures", default=str(ROOT / "data" / "structures"))
    ap.add_argument("--variant", choices=["modeller_sc", "modeller_env"],
                    default="modeller_sc")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate selections only; no MODELLER licence needed")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run(pathlib.Path(args.pairs),
                       pathlib.Path(args.structures), args.limit)

    free_radius = None if args.variant == "modeller_sc" else 6.0
    df = pd.read_csv(args.pairs, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    struct_dir = pathlib.Path(args.structures)

    ok = fail = 0
    for row in df.itertuples():
        src = struct_dir / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
        if not src.exists():
            fail += 1
            continue
        site = int(row.seq_index) + 1
        target = ONE_TO_THREE[row.mut_aa]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            plain = tmp_path / "wt.pdb"
            with gzip.open(src, "rt") as fh_in, plain.open("w") as fh_out:
                shutil.copyfileobj(fh_in, fh_out)
            out_pdb = tmp_path / "mutant.pdb"
            try:
                mutate(plain, out_pdb, site, target, free_radius)
            except Exception as exc:                            # noqa: BLE001
                print(f"[modeller] {row.pair_id} FAILED: {exc}")
                fail += 1
                continue
            cmd = [sys.executable, str(HERE / "normalize_prediction.py"),
                   "--prediction", str(out_pdb),
                   "--pairs", pathlib.Path(args.pairs).name,
                   "--pair-id", row.pair_id, "--method", args.variant]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[modeller] {row.pair_id} normalise failed: "
                      f"{proc.stdout}{proc.stderr}")
                fail += 1
            else:
                ok += 1
        if (ok + fail) % 25 == 0:
            print(f"[modeller] {ok} ok / {fail} failed")
    print(f"[modeller] done: {ok} ok, {fail} failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
