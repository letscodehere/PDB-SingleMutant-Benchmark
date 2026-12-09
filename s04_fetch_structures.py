"""
Stage 4 -- Coordinate retrieval and chain extraction.

For every (entry, auth_chain) referenced by a prefiltered pair we download the
compressed mmCIF, extract the single polymer chain of interest, and write a
trimmed PDB file.  The downloaded mmCIF is deleted immediately, so peak disk
usage stays at a few megabytes regardless of dataset size.

Two conventions make all downstream work exact and tool-agnostic:

  * The extracted chain is renamed to 'A'.
  * Residues are renumbered to their mmCIF `label_seq_id`, i.e. their 1-based
    index in the entity SEQRES.  Because a wild-type/mutant pair has SEQRES of
    identical length differing at one position, residue *i* of the wild type
    corresponds to residue *i* of the mutant by construction -- no sequence
    alignment is needed at evaluation time, which removes a whole class of
    silent benchmarking errors.

The original author numbering is not thrown away: it is recorded per structure
in data/interim/numbering.jsonl for provenance.

Alternate conformations are resolved to the highest-occupancy altloc; hydrogens,
waters and ligands are dropped from the trimmed chain (ligand composition is
already recorded at entry level in stage 3).

Output: data/structures/<ENTRY>_<CHAIN>.pdb, data/interim/numbering.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import gemmi
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
STRUCT = ROOT / "data" / "structures"
CIF_URL = "https://files.rcsb.org/download/{entry}.cif.gz"

WORKERS = 6
_lock = threading.Lock()


def targets() -> list[tuple[str, str]]:
    df = pd.read_csv(INTERIM / "pairs_prefilter.tsv", sep="\t")
    want: set[tuple[str, str]] = set()
    for _, r in df.iterrows():
        want.add((str(r.wt_entry).upper(), str(r.wt_chain)))
        want.add((str(r.mut_entry).upper(), str(r.mut_chain)))
    return sorted(want)


def fetch_cif(entry: str, attempts: int = 4) -> gemmi.Structure | None:
    url = CIF_URL.format(entry=entry.lower())
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                blob = resp.read()
            text = gzip.decompress(blob).decode("utf-8", "replace")
            doc = gemmi.cif.read_string(text)
            return gemmi.make_structure_from_block(doc.sole_block())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if k == attempts - 1:
                return None
            time.sleep(2 * (k + 1))
        except Exception:                                   # noqa: BLE001
            if k == attempts - 1:
                return None
            time.sleep(2 * (k + 1))
    return None


def extract(entry: str, chain_name: str) -> tuple[bool, dict | None, str]:
    """Write <ENTRY>_<CHAIN>.pdb; return (ok, numbering_record, message)."""
    out = STRUCT / f"{entry}_{chain_name}.pdb.gz"
    if out.exists() and out.stat().st_size > 0:
        return True, None, "cached"

    st = fetch_cif(entry)
    if st is None:
        return False, None, "download/parse failed"

    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    if len(st) == 0:
        return False, None, "no model"
    model = st[0]

    chain = None
    for ch in model:
        if ch.name == chain_name:
            chain = ch
            break
    if chain is None:
        return False, None, f"chain {chain_name} absent"

    new_st = gemmi.Structure()
    new_st.spacegroup_hm = st.spacegroup_hm
    new_st.cell = st.cell
    new_model = gemmi.Model("1")
    new_chain = gemmi.Chain("A")

    numbering = []
    n_res = 0
    for res in chain:
        info = gemmi.find_tabulated_residue(res.name)
        if info is None or not info.is_amino_acid():
            continue
        if res.label_seq is None or res.label_seq < 1:
            continue
        nr = gemmi.Residue()
        nr.name = res.name
        nr.seqid = gemmi.SeqId(int(res.label_seq), " ")
        nr.het_flag = "A"
        for atom in res:
            if atom.element == gemmi.Element("H"):
                continue
            # Drop anisotropic displacement parameters: they double the PDB
            # file size (one ANISOU line per atom) and are never used here.
            atom.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
            nr.add_atom(atom)
        if len(nr) == 0:
            continue
        new_chain.add_residue(nr)
        numbering.append([int(res.label_seq), res.seqid.num,
                          res.seqid.icode.strip(), res.name])
        n_res += 1

    if n_res == 0:
        return False, None, "no modelled amino-acid residues"

    new_model.add_chain(new_chain)
    new_st.add_model(new_model)
    new_st.setup_entities()
    with gzip.open(out, "wt", encoding="utf-8", newline="\n", compresslevel=6) as fh:
        fh.write(new_st.make_pdb_string())

    return True, {"entry": entry, "chain": chain_name,
                  "n_residues": n_res, "numbering": numbering}, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    STRUCT.mkdir(parents=True, exist_ok=True)
    todo = targets()
    if args.limit:
        todo = todo[:args.limit]
    print(f"[s04] {len(todo)} (entry, chain) targets")

    numbering_path = INTERIM / "numbering.jsonl"
    done = 0
    failures: list[tuple[str, str, str]] = []
    t0 = time.time()

    with numbering_path.open("a", encoding="utf-8") as nfh, \
            ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(extract, e, c): (e, c) for e, c in todo}
        for fut, (entry, chain) in futures.items():
            try:
                ok, rec, msg = fut.result()
            except Exception as exc:                       # noqa: BLE001
                ok, rec, msg = False, None, f"exception {exc}"
            done += 1
            if not ok:
                failures.append((entry, chain, msg))
            elif rec is not None:
                with _lock:
                    nfh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if done % 500 == 0 or done == len(todo):
                nfh.flush()
                print(f"[s04] {done}/{len(todo)} "
                      f"({done/max(time.time()-t0,1e-9):.1f}/s), "
                      f"{len(failures)} failures")

    print(f"[s04] complete: {done - len(failures)} written, "
          f"{len(failures)} failures")
    if failures:
        fp = INTERIM / "structure_failures.tsv"
        with fp.open("w", encoding="utf-8") as fh:
            fh.write("entry\tchain\treason\n")
            for e, c, m in failures:
                fh.write(f"{e}\t{c}\t{m}\n")
        print(f"[s04] failure log -> {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
