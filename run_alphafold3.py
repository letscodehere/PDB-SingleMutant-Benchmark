"""
AlphaFold 3 input preparation and output normalisation.

AF3 needs a GPU, a model-parameter licence from Google DeepMind, and its own
genetic-search databases, so it is run on a lab host.  This script does the two
things that have to agree with the benchmark: it writes AF3 input JSONs for the
*mutant* sequences of the benchmark pairs, and it folds AF3's mmCIF output back
into the benchmark layout.

Two protocols are supported, because "predict the mutant structure" can mean
two different experiments:

  af3_seq        the mutant sequence alone.  AF3 is used as a de novo
                 structure predictor; the wild-type structure is not given to
                 it.  This measures whether a general predictor is sensitive
                 to a single substitution at all.
  af3_template   the mutant sequence plus the wild-type structure supplied as a
                 structural template.  This matches the task framing -- wild
                 type plus mutation information as input -- and is the
                 like-for-like comparison against the side-chain methods.

The template block follows the AF3 input schema (dialect "alphafold3",
version 1 ... 3).  AF3's JSON schema has changed across releases; check
`--af3-version` against the installed AF3 and adjust if its validator
complains.  Nothing downstream depends on the JSON, only on the mmCIF output.

Usage
-----
  # 1. write inputs
  python run_alphafold3.py prepare --protocol af3_template --out-dir af3_in
  # 2. run AF3 yourself, e.g.
  #    python run_alphafold.py --input_dir=af3_in --output_dir=af3_out \
  #        --model_dir=$AF3_MODELS
  # 3. fold the predictions back in
  python run_alphafold3.py collect --protocol af3_template --af3-out af3_out
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "data"


def wt_mmcif(struct_dir: pathlib.Path, entry: str, chain: str,
             dest: pathlib.Path) -> pathlib.Path | None:
    """Write the trimmed wild-type chain as mmCIF for use as a template."""
    import gemmi
    src = struct_dir / f"{entry}_{chain}.pdb.gz"
    if not src.exists():
        return None
    with gzip.open(src, "rt") as fh:
        st = gemmi.read_pdb_string(fh.read())
    st.setup_entities()
    doc = st.make_mmcif_document()
    dest.write_text(doc.as_string(), encoding="utf-8")
    return dest


def prepare(args: argparse.Namespace) -> int:
    df = pd.read_csv(DATA / args.pairs, sep="\t")
    if args.limit:
        df = df.head(args.limit)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    struct_dir = pathlib.Path(args.structures)
    tpl_dir = out_dir / "templates"
    if args.protocol == "af3_template":
        tpl_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    for row in df.itertuples():
        protein: dict = {"id": "A", "sequence": str(row.mut_seq)}
        if args.protocol == "af3_template":
            tpl = wt_mmcif(struct_dir, row.wt_entry, row.wt_chain,
                           tpl_dir / f"{row.pair_id}_wt.cif")
            if tpl is None:
                continue
            length = len(str(row.mut_seq))
            # Identity mapping: wild type and mutant SEQRES have equal length
            # and differ at exactly one position, so query index i corresponds
            # to template index i throughout.
            protein["templates"] = [{
                "mmcifPath": str(tpl.resolve()),
                "queryIndices": list(range(length)),
                "templateIndices": list(range(length)),
            }]
        payload = {
            "name": row.pair_id,
            "modelSeeds": [1],
            "sequences": [{"protein": protein}],
            "dialect": "alphafold3",
            "version": args.af3_version,
        }
        (out_dir / f"{row.pair_id}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8")
        n += 1
    print(f"[af3] wrote {n} input JSONs -> {out_dir}")
    if args.protocol == "af3_template":
        print(f"[af3] templates -> {tpl_dir}")
    return 0


def collect(args: argparse.Namespace) -> int:
    af3_out = pathlib.Path(args.af3_out)
    df = pd.read_csv(DATA / args.pairs, sep="\t")
    ok = miss = fail = 0
    for row in df.itertuples():
        # AF3 writes <output_dir>/<name_lowercased>/<name>_model.cif
        candidates = list(af3_out.glob(f"**/{row.pair_id}*model*.cif"))
        candidates += list(af3_out.glob(f"**/{row.pair_id.lower()}*model*.cif"))
        if not candidates:
            miss += 1
            continue
        pred = sorted(candidates)[0]
        cmd = [sys.executable, str(HERE / "normalize_prediction.py"),
               "--prediction", str(pred), "--pairs", args.pairs,
               "--pair-id", row.pair_id, "--method", args.protocol]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            ok += 1
        else:
            fail += 1
            print(f"[af3] {row.pair_id}: {proc.stdout}{proc.stderr}".strip())
    print(f"[af3] collected {ok}, missing {miss}, failed {fail}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "collect"):
        p = sub.add_parser(name)
        p.add_argument("--pairs", default="benchmark_test.tsv")
        p.add_argument("--protocol", choices=["af3_seq", "af3_template"],
                       default="af3_template")
        p.add_argument("--structures", default=str(DATA / "structures"))
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--af3-version", type=int, default=1)
        if name == "prepare":
            p.add_argument("--out-dir", default="af3_in")
        else:
            p.add_argument("--af3-out", default="af3_out")
    args = ap.parse_args()
    return prepare(args) if args.cmd == "prepare" else collect(args)


if __name__ == "__main__":
    sys.exit(main())
