"""
Stage 2 -- Entry metadata retrieval.

For every PDB entry appearing in any Hamming-1 candidate pair, pull the
experimental and annotation metadata needed for quality control via the RCSB
Data API (GraphQL).  Results are cached as JSON Lines so later stages and
re-runs never re-query.

Note on provenance: `rcsb_polymer_entity.pdbx_mutation` is depositor-supplied
free text and is useless as a filter (observed values include "YES", "none",
"see sequence details").  We therefore record it only as corroborating evidence
and establish wild-type vs mutant identity in stage 3 by alignment against the
UniProt canonical sequence.

Output: data/interim/entry_metadata.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
GRAPHQL = "https://data.rcsb.org/graphql"
BATCH = 250
WORKERS = 5

QUERY = """
query($ids:[String!]!){
  entries(entry_ids:$ids){
    rcsb_id
    exptl{method}
    rcsb_entry_info{resolution_combined deposited_nonpolymer_entity_instance_count
                    deposited_polymer_entity_instance_count}
    refine{ls_R_factor_R_free ls_R_factor_R_work}
    rcsb_accession_info{initial_release_date}
    polymer_entities{
      rcsb_id
      entity_poly{pdbx_seq_one_letter_code_can}
      rcsb_polymer_entity{pdbx_mutation pdbx_description}
      rcsb_polymer_entity_container_identifiers{
        auth_asym_ids asym_ids
        reference_sequence_identifiers{database_accession database_name}}
    }
    nonpolymer_entities{nonpolymer_comp{chem_comp{id}}}
  }
}"""

_print_lock = threading.Lock()


def entries_in_candidates() -> list[str]:
    ids: set[str] = set()
    with (INTERIM / "candidate_pairs.tsv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            for side in ("chains_a", "chains_b"):
                for chain in row[side].split(","):
                    ids.add(chain.split("_")[0].lower())
    return sorted(ids)


def fetch_batch(ids: list[str], session: requests.Session,
                attempts: int = 4) -> list[dict]:
    for k in range(attempts):
        try:
            resp = session.post(GRAPHQL, json={"query": QUERY,
                                               "variables": {"ids": ids}},
                                timeout=300)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}")
            payload = resp.json()
            if "errors" in payload and not payload.get("data"):
                raise RuntimeError(str(payload["errors"])[:200])
            return [e for e in (payload.get("data", {}).get("entries") or []) if e]
        except Exception as exc:                      # noqa: BLE001
            if k == attempts - 1:
                with _print_lock:
                    print(f"[s02] FAILED batch of {len(ids)}: {exc}")
                return []
            time.sleep(2 * (k + 1))
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="ignore cache and re-fetch everything")
    args = ap.parse_args()

    out = INTERIM / "entry_metadata.jsonl"
    wanted = entries_in_candidates()
    print(f"[s02] {len(wanted)} distinct entries referenced by candidate pairs")

    have: set[str] = set()
    if out.exists() and not args.force:
        with out.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    have.add(json.loads(line)["rcsb_id"].lower())
                except Exception:                      # noqa: BLE001, S112
                    continue
        print(f"[s02] cache holds {len(have)} entries")

    todo = [e for e in wanted if e not in have]
    if not todo:
        print("[s02] nothing to do")
        return 0
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    print(f"[s02] fetching {len(todo)} entries in {len(batches)} batches "
          f"on {WORKERS} workers")

    done = 0
    t0 = time.time()
    mode = "w" if args.force else "a"
    with out.open(mode, encoding="utf-8") as fh, \
            requests.Session() as session, \
            ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result in pool.map(lambda b: fetch_batch(b, session), batches):
            for entry in result:
                fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
            done += 1
            if done % 20 == 0 or done == len(batches):
                fh.flush()
                rate = done / max(time.time() - t0, 1e-9)
                with _print_lock:
                    print(f"[s02] {done}/{len(batches)} batches "
                          f"({rate*BATCH:.0f} entries/s)")
    print(f"[s02] wrote -> {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
