"""
Molecular-dynamics mutant relaxation with OpenMM + PDBFixer.

This is the benchmark's molecular-dynamics method class.  It takes the
wild-type chain plus the mutation, applies the substitution, and relaxes the
structure with an Amber force field in implicit solvent while the
crystallographic backbone is held by harmonic restraints.

Two protocols, so that MD *sampling* can be separated from plain energy
minimisation -- the same question the rotamer_scan / rotamer_repack pair asks
of the discrete methods:

  md_min      restrained energy minimisation only.  The classic "mutate and
              minimise" recipe.  Cheap.
  md_relax    minimisation, then restrained Langevin MD at 300 K, then the
              *medoid* of the production frames (the frame with the smallest
              mean heavy-atom RMSD to all others), then a short final
              minimisation.  The medoid is used rather than the last frame or
              a coordinate average, because averaging frames produces
              unphysical geometry.

Why the backbone is restrained
------------------------------
Every other method in this benchmark keeps the wild-type backbone fixed.
Restraining rather than freeing it makes the comparison like-for-like, so a
difference in score is a difference in side-chain placement and not a
difference in how far the backbone was allowed to drift.  Use --free-backbone
to lift the restraint and measure backbone response instead.

Settings and why
----------------
* amber14 + OBC2 implicit solvent with a 1.0 nm cutoff.  Measured 3.3x faster
  than GBn2 at 1.8 nm with no meaningful difference in local side-chain
  relaxation, which is all this benchmark scores.
* 2 fs timestep with H-bond constraints.  Hydrogen-mass repartitioning at 4 fs
  was tested and went unstable from unminimised crystal coordinates.
* Platform "auto" prefers OpenCL, then CPU.  On the development machine OpenCL
  on an integrated GPU was 19x faster than the CPU platform.

Pairs are processed in a seeded random order and each prediction is written as
soon as it is produced, so an interrupted run leaves an unbiased random subset
rather than a length- or alphabet-biased prefix.  Re-running resumes.

Usage
-----
  python run_md_openmm.py --protocol md_relax --sample 150
  python run_md_openmm.py --protocol md_min --sample 400 --deadline-min 180
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import random
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parents[1]
ROOT = SRC.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

sys.path.insert(0, str(SRC))
from eval import metrics as M                                      # noqa: E402
sys.path.insert(0, str(HERE))
import normalize_prediction as NP                                  # noqa: E402

ONE_TO_THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}
BACKBONE = {"N", "CA", "C", "O"}
MAX_BOND_A = 2.5          # any bond longer than this means a bogus connection


# --------------------------------------------------------------------------
def pick_platform(name: str):
    import openmm
    if name != "auto":
        return openmm.Platform.getPlatformByName(name)
    available = {openmm.Platform.getPlatform(i).getName()
                 for i in range(openmm.Platform.getNumPlatforms())}
    for preferred in ("CUDA", "OpenCL", "CPU"):
        if preferred in available:
            return openmm.Platform.getPlatformByName(preferred)
    raise SystemExit("no OpenMM platform available")


SEGMENT_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def split_chain_at_gaps(pdb_in: pathlib.Path, pdb_out: pathlib.Path) -> int:
    """Give each contiguous run of residues its own chain id.

    Deposited chains contain unmodelled stretches.  OpenMM builds its bond list
    from residues that are *adjacent in the chain*, not adjacent in sequence,
    so it happily bonds the C of the residue before a gap to the N of the
    residue after it -- a 3.8 A "bond" that distorts the whole relaxation.
    Splitting at numbering discontinuities makes each segment a separate
    molecule, and PDBFixer then caps the exposed termini.  The segments are
    merged back into one chain on output, so the written prediction is still a
    single chain numbered by SEQRES index.

    Returns the number of segments.
    """
    lines, prev, seg = [], None, 0
    for line in pdb_in.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            resnum = int(line[22:26])
            if prev is not None and resnum != prev and resnum != prev + 1:
                seg += 1
                lines.append("TER")
            prev = resnum
            if seg >= len(SEGMENT_IDS):
                raise ValueError(f"chain has more than {len(SEGMENT_IDS)} segments")
            lines.append(line[:21] + SEGMENT_IDS[seg] + line[22:])
        elif line.startswith("TER"):
            continue
        else:
            lines.append(line)
    pdb_out.write_text("\n".join(lines) + "\n")
    return seg + 1


def sanitise(wt_pdb: pathlib.Path, out_pdb: pathlib.Path) -> None:
    """Reduce a deposited chain to standard residues, before any splitting.

    Deposited chains carry chemically modified residues (CSD, MSE, SEP ...) as
    ATOM records in the middle of the sequence.  PDBFixer's removeHeterogens
    deletes whatever it cannot parametrise, which *creates* a hole in an
    otherwise contiguous chain -- so splitting on the raw file sees no gap and
    the hole appears later, exactly where it does most damage.  Modified
    residues are therefore replaced by their standard parents first (MSE to
    MET, CSD to CYS, and so on), which keeps the backbone intact, and only
    what remains unparametrisable is removed.
    """
    from pdbfixer import PDBFixer
    import openmm.app as app

    fixer = PDBFixer(filename=str(wt_pdb))
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    with out_pdb.open("w") as fh:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)


def build_mutant(wt_pdb: pathlib.Path, site: int, target_three: str):
    """Apply the substitution and rebuild atoms/hydrogens. Returns (top, pos)."""
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(wt_pdb))

    wt_three = None
    chain_id = "A"
    for chain in fixer.topology.chains():
        for res in chain.residues():
            if int(res.id) == site:
                wt_three, chain_id = res.name, chain.id
    if wt_three is None:
        raise ValueError(f"residue {site} not modelled in the wild-type chain")

    if wt_three != target_three:
        fixer.applyMutations([f"{wt_three}-{site}-{target_three}"], chain_id)
    fixer.findMissingResidues()
    fixer.missingResidues = {}          # do not build unresolved loops
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    return fixer.topology, fixer.positions


def check_bonds(topology, positions) -> None:
    """Refuse a system whose bond list spans a chain break.

    Only bonds *between* residues are checked.  A long bond inside one residue
    means PDBFixer placed a rebuilt atom (typically a terminal OXT) badly, and
    minimisation pulls it straight away; a long bond between two residues means
    the C of one has been joined to the N of another across a gap, which no
    amount of minimisation repairs because the bond should not exist.
    """
    import openmm.unit as unit
    pos = np.asarray(positions.value_in_unit(unit.angstrom))
    for a, b in topology.bonds():
        if a.residue.index == b.residue.index:
            continue
        d = float(np.linalg.norm(pos[a.index] - pos[b.index]))
        if d > MAX_BOND_A:
            raise ValueError(
                f"bond of {d:.1f} A between {a.residue.id}:{a.name} and "
                f"{b.residue.id}:{b.name} -- chain break bonded across a gap")


def medoid_index(frames: np.ndarray) -> int:
    n = len(frames)
    flat = frames.reshape(n, -1)
    d = np.zeros((n, n))
    for i in range(n):
        diff = flat - flat[i]
        d[i] = np.sqrt((diff ** 2).reshape(n, -1).mean(1))
    return int(d.mean(1).argmin())


def simulate(wt_pdb: pathlib.Path, out_pdb: pathlib.Path, site: int,
             target_three: str, args, platform) -> dict:
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    stats: dict = {}
    t0 = time.time()
    clean = wt_pdb.with_name("wt_clean.pdb")
    sanitise(wt_pdb, clean)                 # standard residues only
    split = wt_pdb.with_name("wt_split.pdb")
    stats["n_segments"] = split_chain_at_gaps(clean, split)
    topology, positions = build_mutant(split, site, target_three)
    check_bonds(topology, positions)
    stats["t_prep"] = time.time() - t0

    implicit = "implicit/gbn2.xml" if args.implicit == "gbn2" else "implicit/obc2.xml"
    forcefield = app.ForceField("amber14-all.xml", implicit)
    system = forcefield.createSystem(
        topology, nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=args.cutoff * unit.nanometer, constraints=app.HBonds)
    stats["n_atoms"] = system.getNumParticles()

    if not args.free_backbone:
        restraint = openmm.CustomExternalForce(
            "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addGlobalParameter(
            "k", args.k * unit.kilojoule_per_mole / unit.nanometer ** 2)
        for p in ("x0", "y0", "z0"):
            restraint.addPerParticleParameter(p)
        n_restrained = 0
        for atom in topology.atoms():
            if atom.name in BACKBONE and atom.residue.name != "HOH":
                restraint.addParticle(
                    atom.index,
                    positions[atom.index].value_in_unit(unit.nanometer))
                n_restrained += 1
        system.addForce(restraint)
        stats["n_restrained"] = n_restrained

    integrator = openmm.LangevinMiddleIntegrator(
        args.temperature * unit.kelvin, 1.0 / unit.picosecond,
        args.dt * unit.picoseconds)
    integrator.setRandomNumberSeed(args.seed)
    sim = app.Simulation(topology, system, integrator, platform)
    sim.context.setPositions(positions)

    t1 = time.time()
    sim.minimizeEnergy(maxIterations=args.min_iterations)
    stats["t_min"] = time.time() - t1

    heavy = [a.index for a in topology.atoms()
             if a.element is not None and a.element.symbol != "H"]

    if args.protocol == "md_relax":
        steps_per_ps = int(round(1.0 / args.dt))
        t2 = time.time()
        sim.context.setVelocitiesToTemperature(
            args.temperature * unit.kelvin, args.seed)
        sim.step(int(args.equil_ps * steps_per_ps))
        stats["t_equil"] = time.time() - t2

        t3 = time.time()
        n_frames = args.frames
        stride = max(int(args.prod_ps * steps_per_ps) // n_frames, 1)
        frames = []
        for _ in range(n_frames):
            sim.step(stride)
            xyz = sim.context.getState(getPositions=True).getPositions(
                asNumpy=True).value_in_unit(unit.angstrom)
            frames.append(np.asarray(xyz))
        stats["t_prod"] = time.time() - t3

        arr = np.asarray(frames)
        k = medoid_index(arr[:, heavy, :])
        stats["medoid_frame"] = k
        sim.context.setPositions(arr[k] * unit.angstrom)
        t4 = time.time()
        sim.minimizeEnergy(maxIterations=args.min_iterations // 2)
        stats["t_final_min"] = time.time() - t4

    state = sim.context.getState(getPositions=True)
    with out_pdb.open("w") as fh:
        app.PDBFile.writeFile(topology, state.getPositions(), fh, keepIds=True)
    # merge the segments back into a single chain 'A' so the prediction is one
    # chain numbered by SEQRES index, as the evaluation harness requires
    merged = [line[:21] + "A" + line[22:] if line.startswith(("ATOM", "HETATM"))
              else line
              for line in out_pdb.read_text().splitlines()
              if not line.startswith("TER")]
    out_pdb.write_text("\n".join(merged) + "\n")
    stats["t_total"] = time.time() - t0
    del sim, integrator, system
    return stats


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="benchmark_test.tsv")
    ap.add_argument("--structures", default=str(DATA / "structures"))
    ap.add_argument("--protocol", choices=["md_min", "md_relax"],
                    default="md_relax")
    ap.add_argument("--method", default="")
    ap.add_argument("--implicit", choices=["obc2", "gbn2"], default="obc2")
    ap.add_argument("--cutoff", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--k", type=float, default=1000.0)
    ap.add_argument("--min-iterations", type=int, default=1000)
    ap.add_argument("--equil-ps", type=float, default=5.0)
    ap.add_argument("--prod-ps", type=float, default=20.0)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--free-backbone", action="store_true")
    ap.add_argument("--platform", default="auto")
    ap.add_argument("--sample", type=int, default=0,
                    help="random subset size (0 = all)")
    ap.add_argument("--deadline-min", type=float, default=0.0,
                    help="stop cleanly after this many minutes (0 = no limit)")
    ap.add_argument("--seed", type=int, default=20260207)
    args = ap.parse_args()
    method = args.method or args.protocol

    df = pd.read_csv(DATA / args.pairs, sep="\t")
    rows = list(df.itertuples())
    random.Random(args.seed).shuffle(rows)        # unbiased if interrupted
    if args.sample:
        rows = rows[:args.sample]

    out_dir = RESULTS / "predictions" / method
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / f"runtime_{method}.jsonl"
    struct_dir = pathlib.Path(args.structures)
    platform = pick_platform(args.platform)

    print(f"[md] protocol={args.protocol} method={method} "
          f"platform={platform.getName()} pairs={len(rows)}", flush=True)

    started = time.time()
    ok = skip = fail = 0
    for i, row in enumerate(rows, 1):
        dest = out_dir / f"{row.pair_id}.pdb.gz"
        if dest.exists():
            skip += 1
            continue
        if args.deadline_min and (time.time() - started) / 60 > args.deadline_min:
            print(f"[md] deadline reached, stopping cleanly", flush=True)
            break
        src = struct_dir / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
        if not src.exists():
            fail += 1
            continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = pathlib.Path(tmp)
                plain = tmp_path / "wt.pdb"
                with gzip.open(src, "rt") as fi, plain.open("w") as fo:
                    shutil.copyfileobj(fi, fo)
                raw = tmp_path / "md.pdb"
                stats = simulate(plain, raw, int(row.seq_index) + 1,
                                 ONE_TO_THREE[row.mut_aa], args, platform)
                chain = NP.normalise(raw, expected_seq=str(row.mut_seq),
                                     site=int(row.seq_index) + 1,
                                     expected_aa=str(row.mut_aa))
                M.write_chain(chain, dest)
            stats.update(pair_id=row.pair_id, method=method,
                         seq_len=int(row.seq_len))
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stats) + "\n")
            ok += 1
            print(f"[md] {i}/{len(rows)} {row.pair_id} ok "
                  f"({stats['t_total']:.0f}s, {stats['n_atoms']} atoms, "
                  f"len {int(row.seq_len)})", flush=True)
        except Exception as exc:                                # noqa: BLE001
            fail += 1
            print(f"[md] {i}/{len(rows)} {row.pair_id} FAILED: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            if args.verbose if hasattr(args, "verbose") else False:
                traceback.print_exc()

    elapsed = (time.time() - started) / 60
    print(f"[md] done: {ok} ok, {skip} already present, {fail} failed "
          f"({elapsed:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
