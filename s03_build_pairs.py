"""
Stage 3 -- Pair assembly, quality control and wild-type assignment.

Works entirely from the stage-2 metadata cache, so the pair definition is at the
level of *polymer entities* rather than chains.

Pipeline (each step's survivor count is recorded for the filter funnel):

  F1  entity has a canonical SEQRES of 50-1000 standard residues
  F2  parent entry is a single-method X-ray structure
  F3  resolution <= RES_MAX and R-free present and <= RFREE_MAX
  F4  entity maps to exactly one UniProt accession
  F5  two surviving entities differ at exactly one sequence position
  F6  both entities share the same UniProt accession
  F7  the differing position maps onto the UniProt canonical sequence, and
      exactly one of the two residues equals the canonical residue
      -> that entity is the wild type, the other is the single-site mutant

Step F7 is the reason we do not trust `pdbx_mutation`: it establishes wild-type
identity from the reference proteome rather than from depositor free text, and
it automatically rejects pairs in which *both* structures carry engineered
substitutions at the differing site (direction undefined).

For each (WT, mutant) sequence pair many entries may exist.  One representative
entry per side is chosen deterministically by
(best resolution, then lowest R-free, then earliest release, then PDB id).

Output: data/interim/pairs_prefilter.tsv, results/funnel_dataset.json
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import pathlib
import sys
import time

import requests
from Bio import Align

ROOT = pathlib.Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN, MAX_LEN = 50, 1000
RES_MAX = 2.5        # angstrom
RFREE_MAX = 0.30
XRAY = "X-RAY DIFFRACTION"

UNIPROT_BATCH = 400


# --------------------------------------------------------------------------- #
# metadata loading
# --------------------------------------------------------------------------- #

class Entity:
    __slots__ = ("entity_id", "entry_id", "seq", "acc", "auth_chains",
                 "resolution", "rfree", "released", "description", "mutation_text",
                 "n_ligand_inst", "ligands")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    @property
    def rank_key(self):
        """Lower is better."""
        return (self.resolution,
                self.rfree if self.rfree is not None else 9.9,
                self.released or "9999",
                self.entry_id)


def load_entities(funnel: collections.Counter) -> list[Entity]:
    path = INTERIM / "entry_metadata.jsonl"
    out: list[Entity] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            funnel["entries_considered"] += 1

            methods = [m.get("method") for m in (entry.get("exptl") or [])]
            info = entry.get("rcsb_entry_info") or {}
            res_list = info.get("resolution_combined") or []
            refine = entry.get("refine") or [{}]
            rfree = (refine[0] or {}).get("ls_R_factor_R_free")
            released = ((entry.get("rcsb_accession_info") or {})
                        .get("initial_release_date") or "")[:10]
            ligands = sorted({
                ((ne.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id")
                for ne in (entry.get("nonpolymer_entities") or [])
                if ((ne.get("nonpolymer_comp") or {}).get("chem_comp") or {}).get("id")
            })

            # F2: single-method X-ray only
            is_xray = len(methods) == 1 and methods[0] == XRAY
            # F3
            resolution = min(res_list) if res_list else None
            good_quality = (resolution is not None and resolution <= RES_MAX
                            and rfree is not None and rfree <= RFREE_MAX)

            for pe in (entry.get("polymer_entities") or []):
                funnel["entities_considered"] += 1
                seq = (pe.get("entity_poly") or {}).get(
                    "pdbx_seq_one_letter_code_can") or ""
                seq = "".join(seq.split()).upper()

                # F1
                if not (MIN_LEN <= len(seq) <= MAX_LEN) or not set(seq) <= STANDARD_AA:
                    continue
                funnel["f1_sequence_ok"] += 1
                if not is_xray:
                    continue
                funnel["f2_xray"] += 1
                if not good_quality:
                    continue
                funnel["f3_resolution_rfree"] += 1

                cid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                accs = sorted({r.get("database_accession")
                               for r in (cid.get("reference_sequence_identifiers") or [])
                               if r.get("database_name") == "UniProt"
                               and r.get("database_accession")})
                # F4
                if len(accs) != 1:
                    continue
                funnel["f4_single_uniprot"] += 1

                out.append(Entity(
                    entity_id=pe["rcsb_id"],
                    entry_id=entry["rcsb_id"].upper(),
                    seq=seq,
                    acc=accs[0],
                    auth_chains=sorted(cid.get("auth_asym_ids") or []),
                    resolution=resolution,
                    rfree=rfree,
                    released=released,
                    description=((pe.get("rcsb_polymer_entity") or {})
                                 .get("pdbx_description") or ""),
                    mutation_text=((pe.get("rcsb_polymer_entity") or {})
                                   .get("pdbx_mutation") or ""),
                    n_ligand_inst=info.get(
                        "deposited_nonpolymer_entity_instance_count") or 0,
                    ligands=ligands,
                ))
    return out


# --------------------------------------------------------------------------- #
# Hamming-1 detection (same exact bucketing argument as stage 1)
# --------------------------------------------------------------------------- #

def hamming1_sequence_pairs(seqs: list[str]) -> list[tuple[str, str, int]]:
    buckets: dict[tuple, list[int]] = collections.defaultdict(list)
    for i, s in enumerate(seqs):
        h = len(s) // 2
        buckets[(len(s), 0, s[:h])].append(i)
        buckets[(len(s), 1, s[h:])].append(i)
    seen: set[tuple[int, int]] = set()
    out = []
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        for i, j in itertools.combinations(idxs, 2):
            key = (i, j) if i < j else (j, i)
            if key in seen:
                continue
            seen.add(key)
            a, b = seqs[i], seqs[j]
            diff = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
            if len(diff) == 1:
                out.append((a, b, diff[0]))
    return out


# --------------------------------------------------------------------------- #
# UniProt canonical sequences
# --------------------------------------------------------------------------- #

def fetch_uniprot(accs: list[str]) -> dict[str, str]:
    cache_path = RAW / "uniprot_canonical.json"
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    todo = [a for a in accs if a not in cache]
    if todo:
        print(f"[s03] fetching {len(todo)} UniProt canonical sequences")
        url = "https://rest.uniprot.org/uniprotkb/accessions"
        with requests.Session() as session:
            for i in range(0, len(todo), UNIPROT_BATCH):
                chunk = todo[i:i + UNIPROT_BATCH]
                text = ""
                for attempt in range(4):
                    try:
                        r = session.get(url,
                                        params={"accessions": ",".join(chunk),
                                                "format": "fasta"},
                                        timeout=180)
                        if r.status_code == 200:
                            text = r.text
                            break
                        raise RuntimeError(f"HTTP {r.status_code}")
                    except Exception as exc:               # noqa: BLE001
                        if attempt == 3:
                            print(f"[s03] uniprot batch failed: {exc}")
                        else:
                            time.sleep(2 * (attempt + 1))
                acc = None
                parts: list[str] = []
                for line in text.splitlines():
                    if line.startswith(">"):
                        if acc:
                            cache[acc] = "".join(parts)
                        # >sp|P12345|NAME ...
                        bits = line[1:].split("|")
                        acc = bits[1] if len(bits) > 2 else None
                        parts = []
                    elif acc:
                        parts.append(line.strip())
                if acc:
                    cache[acc] = "".join(parts)
                # mark misses so we do not retry them forever
                for a in chunk:
                    cache.setdefault(a, "")
                print(f"[s03]   uniprot {min(i+UNIPROT_BATCH, len(todo))}/{len(todo)}")
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def build_aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -12.0
    al.extend_gap_score = -0.5
    # terminal gaps are free: PDB constructs are fragments of the full protein
    al.target_end_gap_score = 0.0
    al.target_internal_open_gap_score = -12.0
    al.query_end_gap_score = 0.0
    return al


def map_to_uniprot(aligner, pdb_seq: str, canonical: str,
                   idx: int) -> int | None:
    """Map 0-based index in pdb_seq to 0-based index in canonical, or None."""
    if not canonical:
        return None
    try:
        aln = aligner.align(canonical, pdb_seq)[0]
    except Exception:                                      # noqa: BLE001
        return None
    for (c0, c1), (p0, p1) in zip(aln.aligned[0], aln.aligned[1]):
        if p0 <= idx < p1:
            return c0 + (idx - p0)
    return None


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs", type=int, default=0,
                    help="debug cap on assembled pairs (0 = no cap)")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    funnel: collections.Counter = collections.Counter()

    entities = load_entities(funnel)
    print(f"[s03] {len(entities)} entities survive entity/entry QC")

    by_seq: dict[str, list[Entity]] = collections.defaultdict(list)
    for e in entities:
        by_seq[e.seq].append(e)
    seqs = list(by_seq)
    print(f"[s03] {len(seqs)} distinct sequences")

    seq_pairs = hamming1_sequence_pairs(seqs)
    funnel["f5_hamming1_sequence_pairs"] = len(seq_pairs)
    print(f"[s03] {len(seq_pairs)} Hamming-1 sequence pairs after QC")

    # F6: same UniProt accession on both sides
    same_acc = []
    for a, b, pos in seq_pairs:
        accs_a = {e.acc for e in by_seq[a]}
        accs_b = {e.acc for e in by_seq[b]}
        shared = accs_a & accs_b
        if len(shared) == 1:
            same_acc.append((a, b, pos, next(iter(shared))))
    funnel["f6_same_uniprot"] = len(same_acc)
    print(f"[s03] {len(same_acc)} pairs share exactly one UniProt accession")

    canon = fetch_uniprot(sorted({acc for *_, acc in same_acc}))
    aligner = build_aligner()

    rows = []
    t0 = time.time()
    for n, (a, b, pos, acc) in enumerate(same_acc, 1):
        if n % 250 == 0:
            print(f"[s03] aligning {n}/{len(same_acc)} "
                  f"({n/max(time.time()-t0,1e-9):.0f}/s)")
        canonical = canon.get(acc, "")
        up_idx = map_to_uniprot(aligner, a, canonical, pos)
        if up_idx is None or not (0 <= up_idx < len(canonical)):
            continue
        ref_aa = canonical[up_idx]
        aa_a, aa_b = a[pos], b[pos]
        if ref_aa == aa_a and ref_aa != aa_b:
            wt_seq, mut_seq, wt_aa, mut_aa = a, b, aa_a, aa_b
        elif ref_aa == aa_b and ref_aa != aa_a:
            wt_seq, mut_seq, wt_aa, mut_aa = b, a, aa_b, aa_a
        else:
            continue                      # F7 reject: direction undefined
        funnel["f7_wt_assigned"] += 1

        wt = min(by_seq[wt_seq], key=lambda e: e.rank_key)
        mut = min(by_seq[mut_seq], key=lambda e: e.rank_key)
        if wt.entry_id == mut.entry_id:
            continue
        funnel["f7_distinct_entries"] += 1

        rows.append({
            "pair_id": f"{wt.entry_id}_{wt.auth_chains[0]}__"
                       f"{mut.entry_id}_{mut.auth_chains[0]}",
            "uniprot": acc,
            "wt_entry": wt.entry_id, "wt_entity": wt.entity_id,
            "wt_chain": wt.auth_chains[0],
            "mut_entry": mut.entry_id, "mut_entity": mut.entity_id,
            "mut_chain": mut.auth_chains[0],
            "wt_aa": wt_aa, "mut_aa": mut_aa,
            "seq_index": pos,                   # 0-based in SEQRES
            "uniprot_index": up_idx,            # 0-based in canonical
            "uniprot_resnum": up_idx + 1,
            "mutation_uniprot": f"{wt_aa}{up_idx+1}{mut_aa}",
            "seq_len": len(wt_seq),
            "wt_resolution": wt.resolution, "mut_resolution": mut.resolution,
            "wt_rfree": wt.rfree, "mut_rfree": mut.rfree,
            "wt_released": wt.released, "mut_released": mut.released,
            "wt_n_alt_entries": len(by_seq[wt_seq]),
            "mut_n_alt_entries": len(by_seq[mut_seq]),
            "wt_ligands": ";".join(wt.ligands),
            "mut_ligands": ";".join(mut.ligands),
            "description": mut.description.replace("\t", " "),
            "wt_seq": wt_seq,
            "mut_seq": mut_seq,
        })
        if args.max_pairs and len(rows) >= args.max_pairs:
            break

    print(f"[s03] {len(rows)} pairs with assigned wild-type direction")

    out = INTERIM / "pairs_prefilter.tsv"
    if rows:
        cols = list(rows[0])
        with out.open("w", encoding="utf-8", newline="") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"[s03] wrote -> {out}")

    (RESULTS / "funnel_dataset.json").write_text(
        json.dumps(dict(funnel), indent=2), encoding="utf-8")
    print("[s03] funnel:", json.dumps(dict(funnel), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
