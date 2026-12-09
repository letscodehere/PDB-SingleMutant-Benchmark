"""
Stage 12 -- the experimental reproducibility floor.

Every number in the benchmark is a distance between two crystal structures.
Some of that distance is the mutation; the rest is everything else that differs
between two crystallographic experiments -- crystal form, packing, ligands,
temperature, refinement protocol, and coordinate error.  Without measuring the
second part, a method's error cannot be interpreted: 1.7 A might be poor, or it
might be at the floor.

This stage measures the floor directly, using the same pipeline, the same
quality control and the same metrics, on pairs of structures that differ by
*nothing*: two independent depositions of the identical sequence of the same
protein.  Anything those pairs disagree about is, by construction, not caused
by a mutation.

  stage select   choose replicate pairs from the cached entry metadata
  stage fetch    download and trim the chains (same extractor as stage 4)
  stage score    compute the same metrics, plus per-residue side-chain
                 agreement at randomly chosen sites

The selection applies the entity-level filters of stage 3 unchanged, so the
replicate set and the mutation set are drawn from the same population and the
comparison is like-for-like.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
INTERIM = ROOT / "data" / "interim"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
STRUCT = DATA / "structures"

from eval import metrics as M                                      # noqa: E402

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 50, 1000
MAX_RES, MAX_RFREE = 2.5, 0.30
SEED = 20260207
SITES_PER_PAIR = 5


# --------------------------------------------------------------------------- #
def stage_select(args) -> int:
    """Entity-level QC identical to stage 3, then group by exact sequence."""
    by_seq: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    n_entries = n_entities = 0

    with (INTERIM / "entry_metadata.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            n_entries += 1
            methods = [e.get("method") for e in (rec.get("exptl") or [])]
            if methods != ["X-RAY DIFFRACTION"]:
                continue
            info = rec.get("rcsb_entry_info") or {}
            res = (info.get("resolution_combined") or [None])[0]
            if res is None or res > MAX_RES:
                continue
            refine = (rec.get("refine") or [{}])[0] or {}
            rfree = refine.get("ls_R_factor_R_free")
            if rfree is None or rfree > MAX_RFREE:
                continue
            entry = rec["rcsb_id"].upper()
            ligands = sorted({
                (ne.get("nonpolymer_comp") or {}).get("chem_comp", {}).get("id")
                for ne in (rec.get("nonpolymer_entities") or [])} - {None})

            for ent in rec.get("polymer_entities") or []:
                n_entities += 1
                seq = ((ent.get("entity_poly") or {})
                       .get("pdbx_seq_one_letter_code_can") or "").upper()
                if not (MIN_LEN <= len(seq) <= MAX_LEN):
                    continue
                if set(seq) - STANDARD:
                    continue
                ids = ent.get("rcsb_polymer_entity_container_identifiers") or {}
                refs = [r for r in (ids.get("reference_sequence_identifiers") or [])
                        if r.get("database_name") == "UniProt"]
                accs = sorted({r["database_accession"] for r in refs})
                if len(accs) != 1:
                    continue
                chains = ids.get("auth_asym_ids") or []
                if not chains:
                    continue
                by_seq[(accs[0], seq)].append({
                    "entry": entry, "chain": chains[0],
                    "entity": ent.get("rcsb_id"), "resolution": float(res),
                    "rfree": float(rfree), "ligands": ";".join(ligands),
                    "uniprot": accs[0], "seq_len": len(seq),
                    "description": ((ent.get("rcsb_polymer_entity") or {})
                                    .get("pdbx_description") or ""),
                })

    rng = random.Random(SEED)
    rows = []
    for (acc, _seq), members in by_seq.items():
        # distinct entries only: two chains of one entry are the same experiment
        uniq: dict[str, dict] = {}
        for m in members:
            cur = uniq.get(m["entry"])
            if cur is None or m["resolution"] < cur["resolution"]:
                uniq[m["entry"]] = m
        if len(uniq) < 2:
            continue
        # one pair per protein, matching the mutation set's protein diversity
        chosen = rng.sample(sorted(uniq.values(), key=lambda d: d["entry"]), 2)
        a, b = chosen
        rows.append({
            "pair_id": f"{a['entry']}_{a['chain']}__{b['entry']}_{b['chain']}",
            "uniprot": acc,
            "a_entry": a["entry"], "a_chain": a["chain"],
            "b_entry": b["entry"], "b_chain": b["chain"],
            "seq_len": a["seq_len"],
            "a_resolution": a["resolution"], "b_resolution": b["resolution"],
            "a_rfree": a["rfree"], "b_rfree": b["rfree"],
            "a_ligands": a["ligands"], "b_ligands": b["ligands"],
            "ligand_match": int(a["ligands"] == b["ligands"]),
            "description": a["description"],
        })

    df = pd.DataFrame(rows)
    rng2 = random.Random(SEED + 1)
    if args.max_pairs and len(df) > args.max_pairs:
        keep = rng2.sample(range(len(df)), args.max_pairs)
        df = df.iloc[sorted(keep)].reset_index(drop=True)
    out = INTERIM / "replicate_pairs_selected.tsv"
    df.to_csv(out, sep="\t", index=False)
    print(f"[s12] {n_entries} entries, {n_entities} entities scanned")
    print(f"[s12] {len(by_seq)} distinct (protein, sequence) groups")
    print(f"[s12] {len(rows)} proteins with >=2 independent depositions")
    print(f"[s12] wrote {len(df)} replicate pairs -> {out}")
    return 0


# --------------------------------------------------------------------------- #
def stage_fetch(args) -> int:
    import s04_fetch_structures as S4

    df = pd.read_csv(INTERIM / "replicate_pairs_selected.tsv", sep="\t")
    want = set()
    for r in df.itertuples():
        want.add((r.a_entry, r.a_chain))
        want.add((r.b_entry, r.b_chain))
    todo = [(e, c) for e, c in sorted(want)
            if not (STRUCT / f"{e}_{c}.pdb.gz").exists()]
    print(f"[s12] {len(want)} chains needed, {len(todo)} to download")

    ok = fail = 0
    for i, (entry, chain) in enumerate(todo, 1):
        got, _rec, msg = S4.extract(entry, chain)
        if got:
            ok += 1
        else:
            fail += 1
        if i % 25 == 0:
            print(f"[s12] fetched {i}/{len(todo)} ({ok} ok, {fail} failed)",
                  flush=True)
    print(f"[s12] fetch done: {ok} ok, {fail} failed")
    return 0


# --------------------------------------------------------------------------- #
def score_pair(row, rng: random.Random) -> tuple[dict | None, list[dict]]:
    pa = STRUCT / f"{row.a_entry}_{row.a_chain}.pdb.gz"
    pb = STRUCT / f"{row.b_entry}_{row.b_chain}.pdb.gz"
    if not (pa.exists() and pb.exists()):
        return None, []
    A, B = M.read_chain(pa), M.read_chain(pb)
    common = [i for i in sorted(set(A.resnums) & set(B.resnums))
              if A.atom(i, "CA") is not None and B.atom(i, "CA") is not None
              and A.resname(i) == B.resname(i)]
    if len(common) < 30:
        return None, []
    ca_a = np.array([A.atom(i, "CA") for i in common])
    ca_b = np.array([B.atom(i, "CA") for i in common])
    coverage = len(common) / max(int(row.seq_len), 1)

    rec = {
        "pair_id": row.pair_id, "uniprot": row.uniprot,
        "seq_len": int(row.seq_len), "n_common": len(common),
        "coverage": round(coverage, 4),
        "ca_rmsd": round(M.rmsd_superposed(ca_b, ca_a), 4),
        "tm_score": round(M.tm_score(ca_b, ca_a), 4),
        "lddt_pair": round(M.lddt(A, B, common), 4),
        "a_resolution": row.a_resolution, "b_resolution": row.b_resolution,
        "worst_resolution": max(row.a_resolution, row.b_resolution),
        "ligand_match": int(row.ligand_match),
    }

    # per-residue side-chain agreement at randomly chosen sites
    rot, trans = M.kabsch(ca_b, ca_a)
    candidates = []
    for i in common:
        name = A.resname(i)
        if name in ("GLY", "ALA") or name not in M.SIDECHAIN_ATOMS:
            continue
        want = set(M.SIDECHAIN_ATOMS[name])
        if want <= set(A.atoms(i)) and want <= set(B.atoms(i)):
            candidates.append(i)
    sites = []
    if candidates:
        for i in rng.sample(candidates, min(SITES_PER_PAIR, len(candidates))):
            name = A.resname(i)
            b_atoms = {n: M.apply_transform(x[None, :], rot, trans)[0]
                       for n, x in B.atoms(i).items()}
            sc = M.sidechain_rmsd(name, A.atoms(i), b_atoms)
            chi_a = M.chi_angles(name, A.atoms(i))
            chi_b = M.chi_angles(name, B.atoms(i))
            d1 = (M.angle_diff(chi_a[0], chi_b[0])
                  if chi_a and chi_b and chi_a[0] is not None
                  and chi_b[0] is not None else float("nan"))
            sites.append({
                "pair_id": row.pair_id, "uniprot": row.uniprot, "resnum": i,
                "resname": name, "aa": M.THREE_TO_ONE.get(name, "X"),
                "sc_rmsd": round(float(sc), 4) if sc == sc else float("nan"),
                "chi1_diff": round(float(d1), 2) if d1 == d1 else float("nan"),
                "chi1_agree": int(d1 < 40) if d1 == d1 else -1,
                "rsa": round(float(M.relative_sasa_site(A, i)), 4),
                "worst_resolution": max(row.a_resolution, row.b_resolution),
                "ligand_match": int(row.ligand_match),
            })
    return rec, sites


def stage_score(args) -> int:
    df = pd.read_csv(INTERIM / "replicate_pairs_selected.tsv", sep="\t")
    rng = random.Random(SEED + 2)
    pair_rows, site_rows = [], []
    for i, row in enumerate(df.itertuples(), 1):
        try:
            rec, sites = score_pair(row, rng)
        except Exception as exc:                                # noqa: BLE001
            print(f"[s12] {row.pair_id} failed: {type(exc).__name__}: {exc}")
            continue
        if rec is not None:
            pair_rows.append(rec)
            site_rows.extend(sites)
        if i % 50 == 0:
            print(f"[s12] scored {i}/{len(df)} ({len(pair_rows)} usable)",
                  flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pair_rows).to_csv(RESULTS / "replicate_pairs.tsv",
                                   sep="\t", index=False)
    pd.DataFrame(site_rows).to_csv(RESULTS / "replicate_sites.tsv",
                                   sep="\t", index=False)
    print(f"[s12] {len(pair_rows)} replicate pairs, {len(site_rows)} sites")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "fetch", "score", "all"])
    ap.add_argument("--max-pairs", type=int, default=700)
    args = ap.parse_args()
    if args.stage in ("select", "all"):
        stage_select(args)
    if args.stage in ("fetch", "all"):
        stage_fetch(args)
    if args.stage in ("score", "all"):
        stage_score(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
