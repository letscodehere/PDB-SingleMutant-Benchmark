"""
Stage 7 -- Rotamer template library.

The mutant-modelling baselines need to place a new side chain on a given
backbone.  Rather than hard-coding ideal bond lengths and angles, we harvest
*real* side-chain fragments from experimental structures and graft them.

For every residue of every wild-type chain in the **development split** we
  * compute chi1 and chi2,
  * express the side-chain heavy atoms in the local backbone frame defined by
    (N, CA, C) of that residue,
  * bin by residue type and rotamer well (chi1 in 3 wells, chi2 in 3 wells),
and keep up to N_PER_BIN representatives per bin together with the observed
population of the bin, which serves as the rotamer prior.

Grafting a template onto a target backbone is then an exact rigid-body
operation: the template's local frame is by construction the identity, so the
side chain is placed by applying the target residue's own (N, CA, C) frame.
This yields physically realistic internal geometry without any force field.

Leakage control: only development-split accessions contribute.  Test-split
proteins never donate a side chain to the library that is later used to predict
them.

Output: data/rotamer_library.npz, results/rotamer_library_stats.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval import metrics as M                                   # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STRUCT = DATA / "structures"
RESULTS = ROOT / "results"

N_PER_BIN = 12
MIN_BIN_POP = 3

# Chi wells: gauche+ (~ +60), trans (~180), gauche- (~ -60).
WELL_EDGES = (0.0, 120.0, 240.0)       # applied to chi mod 360


def chi_well(chi: float | None) -> int:
    if chi is None:
        return -1
    x = chi % 360.0
    if x < 120.0:
        return 0                        # ~0..120  (gauche+)
    if x < 240.0:
        return 1                        # ~120..240 (trans)
    return 2                            # ~240..360 (gauche-)


def local_frame(n: np.ndarray, ca: np.ndarray, c: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal frame (rows = axes) and origin for a residue backbone.

    x along CA->N, z normal to the N-CA-C plane, y completing the right-handed
    set.  Returned as (R, origin) such that local = (global - origin) @ R.T
    """
    e1 = n - ca
    e1 = e1 / np.linalg.norm(e1)
    v = c - ca
    e3 = np.cross(e1, v)
    e3 = e3 / np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3]), ca


def to_local(xyz: np.ndarray, rot: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return (xyz - origin) @ rot.T


def to_global(local: np.ndarray, rot: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return local @ rot + origin


def harvest(paths: list[pathlib.Path]) -> dict:
    """Collect side-chain fragments in local frames, keyed by (res, w1, w2)."""
    bins: dict[tuple[str, int, int], list[tuple[list[str], np.ndarray]]] = \
        collections.defaultdict(list)
    population: collections.Counter = collections.Counter()
    # Rotamer preferences depend on the local backbone conformation, which is
    # the basis of every backbone-dependent rotamer library.  The coordinate
    # templates are not duplicated per backbone bin -- only the prior is made
    # conditional -- so the library stays small while a method can ask which
    # rotamer is likely given the backbone it must build onto.
    population_bb: collections.Counter = collections.Counter()
    n_res = n_used = 0

    for k, path in enumerate(paths, 1):
        if k % 200 == 0:
            print(f"[s07] harvested {k}/{len(paths)} chains, "
                  f"{n_used} usable residues")
        try:
            chain = M.read_chain(path)
        except Exception:                                       # noqa: BLE001
            continue
        for i in chain.resnums:
            resname = chain.resname(i)
            n_res += 1
            if resname in (None, "GLY", "ALA"):
                continue
            atoms = chain.atoms(i)
            if not all(a in atoms for a in ("N", "CA", "C")):
                continue
            sc_names = [a for a in atoms
                        if a not in M.BACKBONE and a != "OXT"]
            if not sc_names:
                continue
            chi1, chi2 = M.chi_angles(resname, atoms)
            if chi1 is None:
                continue
            key = (resname, chi_well(chi1), chi_well(chi2))
            population[key] += 1
            try:
                ss = M.secondary_structure(chain, i)
            except Exception:                                   # noqa: BLE001
                ss = "C"
            population_bb[(resname, ss, chi_well(chi1), chi_well(chi2))] += 1
            n_used += 1
            if len(bins[key]) >= N_PER_BIN:
                continue
            rot, origin = local_frame(atoms["N"], atoms["CA"], atoms["C"])
            names = sorted(sc_names)
            local = to_local(np.array([atoms[a] for a in names]), rot, origin)
            bins[key].append((names, local))

    print(f"[s07] scanned {n_res} residues, {n_used} contributed to the library")
    return {"bins": bins, "population": population,
            "population_bb": population_bb}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chains", type=int, default=1500,
                    help="cap on development chains scanned (runtime control)")
    args = ap.parse_args()

    dev = pd.read_csv(DATA / "benchmark_dev.tsv", sep="\t")
    # Use wild-type chains of development-split pairs as the donor set.
    donors = sorted({(r.wt_entry, r.wt_chain) for r in dev.itertuples()})
    paths = [STRUCT / f"{e}_{c}.pdb.gz" for e, c in donors]
    paths = [p for p in paths if p.exists()][:args.max_chains]
    print(f"[s07] {len(paths)} development-split donor chains")

    harvested = harvest(paths)
    bins = harvested["bins"]
    population = harvested["population"]

    # serialise: a flat record array of templates plus priors
    keys = [k for k in sorted(bins) if population[k] >= MIN_BIN_POP]
    total_by_res: collections.Counter = collections.Counter()
    for (res, _w1, _w2) in keys:
        total_by_res[res] += population[(res, _w1, _w2)]

    out: dict[str, np.ndarray] = {}
    index = []
    for n, key in enumerate(keys):
        res, w1, w2 = key
        prior = population[key] / max(total_by_res[res], 1)
        for m, (names, local) in enumerate(bins[key]):
            tag = f"{res}|{w1}|{w2}|{m}"
            out[f"coords::{tag}"] = local.astype(np.float32)
            out[f"names::{tag}"] = np.array(names)
            index.append((tag, res, w1, w2, prior, population[key]))

    out["index"] = np.array([f"{t}\t{r}\t{a}\t{b}\t{p:.6g}\t{q}"
                             for t, r, a, b, p, q in index])
    np.savez_compressed(DATA / "rotamer_library.npz", **out)

    # Backbone-conditioned prior, p(rotamer well | residue type, backbone bin).
    # Written alongside rather than inside the template file so that the
    # templates themselves are unchanged and the two can be compared directly.
    pop_bb = harvested["population_bb"]
    total_bb: collections.Counter = collections.Counter()
    for (res, ss, w1, w2), c in pop_bb.items():
        total_bb[(res, ss)] += c
    kept = {k for k in keys}
    bb_prior = {}
    for (res, ss, w1, w2), c in pop_bb.items():
        if (res, w1, w2) not in kept or c < MIN_BIN_POP:
            continue
        bb_prior[f"{res}|{ss}|{w1}|{w2}"] = {
            "prior": c / max(total_bb[(res, ss)], 1), "population": int(c)}
    (DATA / "rotamer_prior_bb.json").write_text(
        json.dumps(bb_prior, indent=0, sort_keys=True), encoding="utf-8")
    print(f"[s07] backbone-conditioned prior: {len(bb_prior)} entries "
          f"over {len(total_bb)} (residue, backbone bin) contexts")

    stats = {
        "donor_chains": len(paths),
        "bins_kept": len(keys),
        "templates": len(index),
        "residue_types": sorted({r for _t, r, *_ in index}),
        "templates_per_residue": {
            r: int(sum(1 for _t, rr, *_ in index if rr == r))
            for r in sorted({r for _t, r, *_ in index})},
        "bin_population_total": int(sum(population.values())),
        "n_per_bin_cap": N_PER_BIN,
        "min_bin_population": MIN_BIN_POP,
    }
    (RESULTS / "rotamer_library_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[s07] library -> {DATA/'rotamer_library.npz'}")
    print("[s07]", json.dumps({k: v for k, v in stats.items()
                               if k != "templates_per_residue"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
