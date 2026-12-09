"""
Glue: turn an arbitrary tool's output into a benchmark-layout prediction.

External predictors emit whatever numbering and chain naming they like --
AlphaFold 3 writes mmCIF numbered from 1 over the input sequence, MODELLER
preserves the template's author numbering, FoldX renumbers its own way.  The
evaluation harness requires a single chain numbered by SEQRES index.

This script performs that normalisation explicitly:

  1. read the prediction (PDB or mmCIF, optionally gzipped)
  2. pick the chain whose sequence best matches the expected mutant sequence
  3. align that chain's observed sequence to the expected mutant SEQRES
  4. renumber each residue to its SEQRES index and rename the chain to 'A'
  5. verify that the residue landing on the mutation site has the expected
     identity, and refuse to write the file if it does not

Step 5 matters: a silent off-by-one in a renumbering step would make a method
look catastrophically bad at the only position the benchmark cares about.  The
script fails loudly instead.

Usage
-----
  python normalize_prediction.py --prediction pred.cif --pairs benchmark_test.tsv \
      --pair-id 1JW8_A__101M_A --method af3_template
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import sys

import gemmi
import pandas as pd
from Bio import Align

SRC = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from eval import metrics as M                                   # noqa: E402

ROOT = SRC.parent
DATA = ROOT / "data"
PRED = ROOT / "results" / "predictions"

ONE_TO_THREE = {v: k for k, v in M.THREE_TO_ONE.items()}


def read_any(path: pathlib.Path) -> gemmi.Structure:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
        inner = pathlib.Path(path.stem)
    else:
        inner = path
    text = raw.decode("utf-8", "replace")
    if inner.suffix.lower() in (".cif", ".mmcif"):
        doc = gemmi.cif.read_string(text)
        st = gemmi.make_structure_from_block(doc.sole_block())
    else:
        st = gemmi.read_pdb_string(text)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    return st


def chain_sequence(chain) -> tuple[str, list]:
    seq, residues = [], []
    for res in chain:
        info = gemmi.find_tabulated_residue(res.name)
        if info is None or not info.is_amino_acid():
            continue
        one = gemmi.find_tabulated_residue(res.name).one_letter_code.upper()
        if one not in M.THREE_TO_ONE.values():
            continue
        seq.append(one)
        residues.append(res)
    return "".join(seq), residues


def build_aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -12.0
    al.extend_gap_score = -0.5
    al.end_gap_score = 0.0
    return al


def normalise(prediction: pathlib.Path, expected_seq: str, site: int,
              expected_aa: str) -> M.Chain:
    st = read_any(prediction)
    if len(st) == 0:
        raise SystemExit("prediction contains no model")
    aligner = build_aligner()

    best = None
    for chain in st[0]:
        seq, residues = chain_sequence(chain)
        if len(seq) < 20:
            continue
        score = aligner.score(expected_seq, seq)
        if best is None or score > best[0]:
            best = (score, seq, residues)
    if best is None:
        raise SystemExit("no protein chain of usable length in the prediction")

    _score, seq, residues = best
    aln = aligner.align(expected_seq, seq)[0]

    out: dict[int, tuple[str, dict]] = {}
    for (e0, e1), (p0, p1) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(e1 - e0):
            seqres_index = e0 + k + 1               # 1-based SEQRES numbering
            res = residues[p0 + k]
            atoms = {}
            for atom in res:
                if atom.element == gemmi.Element("H"):
                    continue
                name = atom.name.strip()
                if name == "OXT":
                    continue
                import numpy as np
                atoms[name] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
            if atoms:
                out[seqres_index] = (res.name.strip().upper(), atoms)

    chain_obj = M.Chain(out)
    got = chain_obj.resname(site)
    want = ONE_TO_THREE[expected_aa]
    if got != want:
        raise SystemExit(
            f"refusing to write: residue at SEQRES position {site} is {got}, "
            f"expected {want}. The prediction's numbering could not be mapped "
            f"reliably -- check the predictor's output before scoring it.")
    return chain_obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--pairs", default="benchmark_test.tsv")
    ap.add_argument("--pair-id", required=True)
    ap.add_argument("--method", required=True)
    args = ap.parse_args()

    df = pd.read_csv(DATA / args.pairs, sep="\t")
    row = df[df["pair_id"] == args.pair_id]
    if row.empty:
        raise SystemExit(f"pair_id {args.pair_id} not in {args.pairs}")
    row = row.iloc[0]

    chain = normalise(pathlib.Path(args.prediction),
                      expected_seq=str(row["mut_seq"]),
                      site=int(row["seq_index"]) + 1,
                      expected_aa=str(row["mut_aa"]))
    out_path = PRED / args.method / f"{args.pair_id}.pdb.gz"
    M.write_chain(chain, out_path)
    print(f"[normalise] {args.method}/{args.pair_id}: "
          f"{len(chain)} residues -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
