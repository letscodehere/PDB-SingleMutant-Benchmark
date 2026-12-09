"""
Stage 9 -- Score predictions against experimental mutant structures.

Scores every method that has a directory under results/predictions/, so local
baselines and externally produced predictions (AlphaFold 3, MODELLER, FoldX,
MD) are treated identically.

Metric panel
------------
Global, computed over all positions modelled in both the prediction and the
experimental mutant, excluding the mutated position:

    ca_rmsd        optimal-superposition CA RMSD
    tm_score       TM-score
    lddt           all-heavy-atom lDDT (superposition free)

Local, computed in the frame set by the *global* CA superposition, over the
shell of residues with any atom within 8 A of the mutated residue:

    local_bb_rmsd        backbone atoms of the shell
    local_allatom_rmsd   all shared heavy atoms of the shell

Mutated residue, the quantity the task is actually about:

    site_sc_rmsd   symmetry-aware side-chain heavy-atom RMSD of the mutated
                   residue, in the global frame
    chi1_error     |delta chi1| in degrees
    chi1_correct   chi1 error <= 40 deg (the conventional rotamer criterion)
    chi2_error     |delta chi2|, folded for symmetric residues

Why the global frame for local metrics: a prediction that places the new side
chain correctly *relative to a locally re-superimposed shell* but displaces the
whole region is not a correct mutant structure.  Scoring in the global frame
keeps local and global error from being double-counted away.

Output: results/per_pair_scores.tsv
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SRC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from eval import metrics as M                                   # noqa: E402

ROOT = SRC.parent
DATA = ROOT / "data"
STRUCT = DATA / "structures"
PRED = ROOT / "results" / "predictions"
RESULTS = ROOT / "results"

LOCAL_RADIUS = 8.0
CHI1_TOLERANCE = 40.0


def score_one(task: dict) -> dict | None:
    pair_id = task["pair_id"]
    method = task["method"]
    pred_path = PRED / method / f"{pair_id}.pdb.gz"
    if not pred_path.exists():
        pred_path = PRED / method / f"{pair_id}.pdb"
    if not pred_path.exists():
        return None

    exp_path = STRUCT / f"{task['mut_entry']}_{task['mut_chain']}.pdb.gz"
    wt_path = STRUCT / f"{task['wt_entry']}_{task['wt_chain']}.pdb.gz"
    site = int(task["seq_index"]) + 1

    out = {"pair_id": pair_id, "method": method, "uniprot": task["uniprot"],
           "mutation": task["mutation_uniprot"], "wt_aa": task["wt_aa"],
           "mut_aa": task["mut_aa"], "status": "ok"}
    try:
        exp = M.read_chain(exp_path)
        pred = M.read_chain(pred_path)
        wt = M.read_chain(wt_path)
    except Exception as exc:                                    # noqa: BLE001
        return {**out, "status": f"read_error:{type(exc).__name__}"}

    common = [i for i in sorted(set(exp.resnums) & set(pred.resnums))
              if exp.resname(i) == pred.resname(i)]
    scored = [i for i in common if i != site]
    if len(scored) < 10:
        return {**out, "status": "too_few_common_residues"}

    ca_pairs = [(pred.atom(i, "CA"), exp.atom(i, "CA")) for i in scored]
    ca_pairs = [(a, b) for a, b in ca_pairs if a is not None and b is not None]
    if len(ca_pairs) < 10:
        return {**out, "status": "too_few_ca"}
    pred_ca = np.array([a for a, _ in ca_pairs])
    exp_ca = np.array([b for _, b in ca_pairs])

    rot, trans = M.kabsch(pred_ca, exp_ca)
    out["n_scored_residues"] = len(scored)
    out["ca_rmsd"] = round(M.rmsd(M.apply_transform(pred_ca, rot, trans),
                                  exp_ca), 4)
    out["tm_score"] = round(M.tm_score(pred_ca, exp_ca, l_ref=len(exp_ca)), 4)

    pred_fit = M.Chain({i: (rn, {n: M.apply_transform(x[None, :], rot, trans)[0]
                                 for n, x in ats.items()})
                        for i, (rn, ats) in pred.residues.items()})

    out["lddt"] = round(M.lddt(exp, pred_fit, resnums=common,
                               exclude_residues={site}), 4)

    # ---- local shell, defined on the experimental mutant ----
    shell = [i for i in M.neighbours_within(exp, site, LOCAL_RADIUS)
             if i != site and i in pred_fit.residues
             and exp.resname(i) == pred_fit.resname(i)]
    out["n_shell"] = len(shell)
    bb_p, bb_e, aa_p, aa_e = [], [], [], []
    for i in shell:
        for name in M.BACKBONE:
            a, b = pred_fit.atom(i, name), exp.atom(i, name)
            if a is not None and b is not None:
                bb_p.append(a)
                bb_e.append(b)
        for name, b in exp.atoms(i).items():
            a = pred_fit.atom(i, name)
            if a is not None:
                aa_p.append(a)
                aa_e.append(b)
    if len(bb_p) >= 4:
        out["local_bb_rmsd"] = round(M.rmsd(np.array(bb_p), np.array(bb_e)), 4)
    if len(aa_p) >= 4:
        out["local_allatom_rmsd"] = round(M.rmsd(np.array(aa_p),
                                                 np.array(aa_e)), 4)

    # ---- the mutated residue ----
    exp_res = exp.residues.get(site)
    pred_res = pred_fit.residues.get(site)
    if exp_res and pred_res:
        exp_name, exp_atoms = exp_res
        pred_name, pred_atoms = pred_res
        out["site_resname_exp"] = exp_name
        out["site_resname_pred"] = pred_name
        out["site_identity_ok"] = int(exp_name == pred_name)
        if exp_name == pred_name:
            expected = M.SIDECHAIN_ATOMS.get(exp_name, [])
            built = [a for a in expected if a in pred_atoms]
            out["n_site_sc_atoms_expected"] = len(expected)
            out["n_site_sc_atoms_built"] = len(built)
            # A method that leaves side-chain atoms unbuilt has not predicted
            # the side chain.  Scoring it on the atoms it happens to provide
            # (typically just CB, which barely moves) would make the least
            # informative method look the most accurate.  The primary metric is
            # therefore defined only for complete predictions; the partial
            # value is kept separately for transparency.
            complete = len(built) == len(expected)
            out["site_sc_complete"] = int(complete)
            partial = round(M.sidechain_rmsd(exp_name, exp_atoms, pred_atoms), 4)
            out["site_sc_rmsd_partial"] = partial
            out["site_sc_rmsd"] = partial if complete else float("nan")
            e1, e2 = M.chi_angles(exp_name, exp_atoms)
            p1, p2 = M.chi_angles(pred_name, pred_atoms)
            if e1 is not None and p1 is not None:
                err1 = M.angle_diff(e1, p1)
                out["chi1_error"] = round(err1, 2)
                out["chi1_correct"] = int(err1 <= CHI1_TOLERANCE)
            if e2 is not None and p2 is not None:
                period = 180.0 if exp_name in M.CHI2_SYMMETRIC else 360.0
                out["chi2_error"] = round(M.angle_diff(e2, p2, period), 2)
            cb_p, cb_e = pred_fit.atom(site, "CB"), exp.atom(site, "CB")
            if cb_p is not None and cb_e is not None:
                out["site_cb_error"] = round(
                    float(np.linalg.norm(cb_p - cb_e)), 4)

    # ---- context carried through for stratified analysis ----
    for key in ("rsa_wt_site", "ss_wt_site", "ca_rmsd_pair", "strict",
                "wt_resolution", "mut_resolution", "seq_len", "ligand_match",
                "n_neighbours_8A"):
        if key in task:
            out[key] = task[key]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="benchmark_test.tsv")
    ap.add_argument("--methods", default="",
                    help="comma list; default = every directory present")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="per_pair_scores.tsv")
    args = ap.parse_args()

    df = pd.read_csv(DATA / args.pairs, sep="\t")
    if args.methods:
        methods = [m for m in args.methods.split(",") if m]
    else:
        methods = sorted(p.name for p in PRED.iterdir() if p.is_dir())
    if not methods:
        print("[s09] no prediction directories found")
        return 1
    print(f"[s09] scoring {len(methods)} methods x {len(df)} pairs: {methods}")

    tasks = []
    for r in df.to_dict("records"):
        base = {k: r[k] for k in r}
        base["ca_rmsd_pair"] = r.get("ca_rmsd")
        for m in methods:
            tasks.append({**base, "method": m})

    rows = []
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(score_one, tasks, chunksize=4):
            done += 1
            if rec is not None:
                rows.append(rec)
            if done % 500 == 0 or done == len(tasks):
                print(f"[s09] {done}/{len(tasks)} "
                      f"({done/max(time.time()-t0,1e-9):.1f}/s)")

    out = pd.DataFrame(rows)
    path = RESULTS / args.out
    out.to_csv(path, sep="\t", index=False)
    print(f"[s09] wrote {len(out)} scored predictions -> {path}")
    if "status" in out:
        print("[s09] statuses:", out["status"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
