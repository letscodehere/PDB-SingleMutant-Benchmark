"""
Stage 5 -- Structure-level quality control and pair annotation.

Applies the checks that require coordinates, and annotates every surviving pair
with the structural descriptors used in the dataset analysis.

Structure-level filters
  G1  both trimmed chains exist and parse
  G2  the mutated position is modelled in *both* structures
  G3  the modelled residue identity matches the identity predicted from the
      SEQRES comparison, in both structures
  G4  the mutated residue has a complete side chain in both structures
  G5  modelled-residue overlap >= MIN_COVERAGE of the SEQRES length

G3 is an end-to-end validation of the entire pipeline: it independently confirms
that the stage-3 sequence indexing, the stage-4 SEQRES renumbering and the
UniProt-based wild-type assignment all agree with the deposited coordinates.
Any pair where they disagree is discarded rather than repaired.

Descriptors are computed after a global CA superposition of the mutant onto the
wild type over all commonly modelled positions.

Output: data/interim/pairs_annotated.tsv, results/funnel_structure.json
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval import metrics as M                                   # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
STRUCT = ROOT / "data" / "structures"
RESULTS = ROOT / "results"

MIN_COVERAGE = 0.80
LOCAL_RADIUS = 8.0

# Expected side-chain heavy atoms per residue type (completeness check, G4);
# single definition, shared with the scorer.
SIDECHAIN_ATOMS = M.SIDECHAIN_ATOMS
ONE_TO_THREE = {v: k for k, v in M.THREE_TO_ONE.items()}


def path_for(entry: str, chain: str) -> pathlib.Path:
    return STRUCT / f"{entry}_{chain}.pdb.gz"


@functools.lru_cache(maxsize=4096)
def cached_site_rsa(path_str: str, site: int) -> float:
    """Relative solvent accessibility of the mutated site in the wild type.

    Only the mutated residue is needed, so the single-site Shrake-Rupley path
    is used: ~9 ms instead of ~1.1 s for the whole chain, which turned this
    from the dominant cost of the stage into a negligible one.  Memoised
    because one wild type serves many mutants.
    """
    return M.relative_sasa_site(M.read_chain(path_str), site)


def annotate(rec: dict) -> dict:
    """Returns the record with QC verdict and descriptors filled in."""
    out = dict(rec)
    out["qc"] = "pending"

    wt_path = path_for(rec["wt_entry"], rec["wt_chain"])
    mut_path = path_for(rec["mut_entry"], rec["mut_chain"])
    if not wt_path.exists() or not mut_path.exists():
        out["qc"] = "G1_missing_structure"
        return out
    try:
        wt = M.read_chain(wt_path)
        mut = M.read_chain(mut_path)
    except Exception as exc:                                    # noqa: BLE001
        out["qc"] = f"G1_parse_error:{type(exc).__name__}"
        return out
    if len(wt) == 0 or len(mut) == 0:
        out["qc"] = "G1_empty_chain"
        return out

    site = int(rec["seq_index"]) + 1                 # SEQRES numbering is 1-based

    # G2
    if site not in wt.residues or site not in mut.residues:
        out["qc"] = "G2_site_not_modelled"
        return out

    # G3 -- identity cross-check against the deposited coordinates
    exp_wt = ONE_TO_THREE.get(rec["wt_aa"])
    exp_mut = ONE_TO_THREE.get(rec["mut_aa"])
    if wt.resname(site) != exp_wt or mut.resname(site) != exp_mut:
        out["qc"] = (f"G3_identity_mismatch:"
                     f"{wt.resname(site)}/{exp_wt}:{mut.resname(site)}/{exp_mut}")
        return out

    # G4 -- side-chain completeness at the mutated position
    for label, chain_obj, resname in (("wt", wt, exp_wt), ("mut", mut, exp_mut)):
        need = SIDECHAIN_ATOMS.get(resname, [])
        have = chain_obj.atoms(site)
        missing = [a for a in need if a not in have]
        if missing or not all(b in have for b in ("N", "CA", "C")):
            out["qc"] = f"G4_incomplete_sidechain_{label}"
            return out

    # G5 -- coverage
    common = sorted(set(wt.resnums) & set(mut.resnums))
    common = [i for i in common if wt.resname(i) == mut.resname(i) or i == site]
    seq_len = int(rec["seq_len"])
    coverage = len(common) / seq_len if seq_len else 0.0
    out["n_common"] = len(common)
    out["coverage"] = round(coverage, 4)
    if coverage < MIN_COVERAGE:
        out["qc"] = "G5_low_coverage"
        return out

    # ---------------- descriptors ----------------
    ca_pairs = [(wt.atom(i, "CA"), mut.atom(i, "CA")) for i in common]
    ca_pairs = [(a, b) for a, b in ca_pairs if a is not None and b is not None]
    if len(ca_pairs) < 10:
        out["qc"] = "G5_too_few_ca"
        return out
    wt_ca = np.array([a for a, _ in ca_pairs])
    mut_ca = np.array([b for _, b in ca_pairs])

    rot, trans = M.kabsch(mut_ca, wt_ca)
    mut_ca_fit = M.apply_transform(mut_ca, rot, trans)
    out["ca_rmsd"] = round(M.rmsd(mut_ca_fit, wt_ca), 4)
    out["tm_score"] = round(M.tm_score(mut_ca, wt_ca, l_ref=len(wt_ca)), 4)

    # superimpose the whole mutant chain into the wild-type frame
    mut_fit = M.Chain({i: (rn, {n: M.apply_transform(x[None, :], rot, trans)[0]
                              for n, x in ats.items()})
                       for i, (rn, ats) in mut.residues.items()})

    out["lddt_pair"] = round(
        M.lddt(wt, mut_fit, resnums=common, exclude_residues={site}), 4)

    shell = [i for i in M.neighbours_within(wt, site, LOCAL_RADIUS)
             if i in mut.residues and i != site]
    out["n_neighbours_8A"] = len(shell)

    bb_w, bb_m = [], []
    aa_w, aa_m = [], []
    for i in shell:
        if wt.resname(i) != mut_fit.resname(i):
            continue
        for name in M.BACKBONE:
            a, b = wt.atom(i, name), mut_fit.atom(i, name)
            if a is not None and b is not None:
                bb_w.append(a)
                bb_m.append(b)
        for name, a in wt.atoms(i).items():
            b = mut_fit.atom(i, name)
            if b is not None:
                aa_w.append(a)
                aa_m.append(b)

    if len(bb_w) >= 4:
        bb_w_a, bb_m_a = np.array(bb_w), np.array(bb_m)
        out["local_bb_rmsd_global_frame"] = round(M.rmsd(bb_m_a, bb_w_a), 4)
        out["local_bb_rmsd_local_frame"] = round(
            M.rmsd_superposed(bb_m_a, bb_w_a), 4)
    if len(aa_w) >= 4:
        out["local_allatom_rmsd_global_frame"] = round(
            M.rmsd(np.array(aa_m), np.array(aa_w)), 4)

    cb_w, cb_m = wt.atom(site, "CB"), mut_fit.atom(site, "CB")
    if cb_w is not None and cb_m is not None:
        out["cb_displacement"] = round(float(np.linalg.norm(cb_w - cb_m)), 4)
    ca_w, ca_m = wt.atom(site, "CA"), mut_fit.atom(site, "CA")
    if ca_w is not None and ca_m is not None:
        out["ca_displacement_site"] = round(float(np.linalg.norm(ca_w - ca_m)), 4)

    try:
        out["rsa_wt_site"] = round(float(cached_site_rsa(str(wt_path), site)), 4)
    except Exception:                                           # noqa: BLE001
        out["rsa_wt_site"] = float("nan")
    out["ss_wt_site"] = M.secondary_structure(wt, site)

    out["ligand_match"] = int(str(rec.get("wt_ligands") or "")
                              == str(rec.get("mut_ligands") or ""))
    out["qc"] = "pass"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="pairs_annotated.tsv")
    ap.add_argument("--restart", action="store_true",
                    help="discard the resume cache and start over")
    ap.add_argument("--serial", action="store_true",
                    help="run in-process with no worker pool (use on hosts "
                         "with little free memory)")
    args = ap.parse_args()

    df = pd.read_csv(INTERIM / "pairs_prefilter.tsv", sep="\t")
    if args.limit:
        df = df.head(args.limit)
    records = df.to_dict("records")

    # Results are streamed to JSON Lines and the stage is resumable: annotating
    # the whole set takes tens of minutes, and losing it to a crash near the end
    # is avoidable.  Re-running picks up where it stopped.
    cache_path = INTERIM / (pathlib.Path(args.out).stem + ".jsonl")
    results: list[dict] = []
    seen: set[str] = set()
    if cache_path.exists() and not args.restart:
        with cache_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:                               # noqa: BLE001, S112
                    continue
                results.append(rec)
                seen.add(str(rec.get("pair_id")))
        print(f"[s05] resuming: {len(seen)} pairs already annotated")
    elif args.restart and cache_path.exists():
        cache_path.unlink()

    todo = [r for r in records if str(r["pair_id"]) not in seen]
    print(f"[s05] annotating {len(todo)} of {len(records)} pairs "
          f"on {args.workers} workers")

    done = 0
    t0 = time.time()
    if todo:
        with cache_path.open("a", encoding="utf-8") as fh:
            if args.serial:
                # No worker processes.  On a host with little free RAM a
                # hard-killed worker either raises BrokenProcessPool or wedges
                # the parent waiting on map(); serial execution removes that
                # failure mode entirely, uses ~140 MB, and is barely slower
                # than two contended workers.
                stream = (annotate(rec) for rec in todo)
                for res in stream:
                    results.append(res)
                    fh.write(json.dumps(res, separators=(",", ":"),
                                        default=str) + "\n")
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        fh.flush()
                        print(f"[s05] {done}/{len(todo)} "
                              f"({done/max(time.time()-t0,1e-9):.1f}/s)")
            else:
                with ProcessPoolExecutor(max_workers=args.workers,
                                         max_tasks_per_child=100) as pool:
                    for res in pool.map(annotate, todo, chunksize=4):
                        results.append(res)
                        fh.write(json.dumps(res, separators=(",", ":"),
                                            default=str) + "\n")
                        done += 1
                        if done % 50 == 0 or done == len(todo):
                            fh.flush()
                            print(f"[s05] {done}/{len(todo)} "
                                  f"({done/max(time.time()-t0,1e-9):.1f}/s)")

    out_df = pd.DataFrame(results)
    out_path = INTERIM / args.out
    out_df.to_csv(out_path, sep="\t", index=False)

    verdicts = collections.Counter(out_df["qc"])
    # collapse the parameterised reasons for a readable funnel
    collapsed: collections.Counter = collections.Counter()
    for k, v in verdicts.items():
        collapsed[str(k).split(":")[0]] += v
    (RESULTS / "funnel_structure.json").write_text(
        json.dumps(collapsed, indent=2), encoding="utf-8")
    print(f"[s05] wrote -> {out_path}")
    print("[s05] verdicts:", json.dumps(collapsed, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
