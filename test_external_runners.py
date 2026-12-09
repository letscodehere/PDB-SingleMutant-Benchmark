"""Validate the external-method runners without the external tools.

AlphaFold 3, MODELLER and FoldX cannot be installed in every environment --
they need a GPU, licence keys, or both.  What *can* be checked anywhere is the
part that most often goes silently wrong: whether the inputs those tools are
handed actually describe the mutation the dataset says they should.  A
one-residue numbering slip here would make a method look catastrophically bad
at the only position the benchmark scores, and would look like a result rather
than a bug.

Run:  python tests/test_external_runners.py
"""
import json
import pathlib
import sys
import tempfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "methods" / "external"))

from eval import metrics as M                                      # noqa: E402

ok = fail = 0
N = 40          # pairs to check per runner; enough to catch systematic slips


def check(label, got, want=True):
    global ok, fail
    good = got == want
    print(("  OK   " if good else "  FAIL ") + f"{label}: {got!r}")
    if good:
        ok += 1
    else:
        fail += 1


df = pd.read_csv(ROOT / "data" / "benchmark_test.tsv", sep="\t").head(N)
STRUCTS = ROOT / "data" / "structures"
ONE_TO_THREE = {v: k for k, v in M.THREE_TO_ONE.items()}

# ---------------------------------------------------------------- shared
print("MUTATION SITE AGREES WITH COORDINATES")
bad_wt = bad_seq = 0
for row in df.itertuples():
    src = STRUCTS / f"{row.wt_entry}_{row.wt_chain}.pdb.gz"
    if not src.exists():
        continue
    site = int(row.seq_index) + 1
    if M.read_chain(src).resname(site) != ONE_TO_THREE[row.wt_aa]:
        bad_wt += 1
    # the dataset's own invariant: the two SEQRES differ at exactly this one
    # position, which is what every runner relies on
    diffs = [i for i, (a, b) in enumerate(zip(row.wt_seq, row.mut_seq)) if a != b]
    if diffs != [int(row.seq_index)]:
        bad_seq += 1
check("wild-type residue present at the site in every structure", bad_wt, 0)
check("sequences differ at exactly the recorded index", bad_seq, 0)

# ---------------------------------------------------------------- AlphaFold 3
print("\nALPHAFOLD 3 INPUT JSON")
import run_alphafold3 as AF3                                       # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    class Args:
        pairs = "benchmark_test.tsv"
        protocol = "af3_template"
        structures = str(STRUCTS)
        limit = 5
        af3_version = 1
        out_dir = tmp
    AF3.prepare(Args())
    written = sorted(pathlib.Path(tmp).glob("*.json"))
    check("input JSONs written", len(written), 5)
    idx = df.set_index("pair_id")
    bad = 0
    for f in written:
        j = json.loads(f.read_text())
        prot = j["sequences"][0]["protein"]
        row = idx.loc[j["name"]]
        tpl = prot["templates"][0]
        if not (prot["sequence"] == row.mut_seq
                and prot["sequence"][int(row.seq_index)] == row.mut_aa
                and j["dialect"] == "alphafold3"
                and len(tpl["queryIndices"]) == len(prot["sequence"])
                and tpl["queryIndices"] == tpl["templateIndices"]
                and pathlib.Path(tpl["mmcifPath"]).is_file()):
            bad += 1
    check("every JSON carries the mutant sequence and a 1:1 template map", bad, 0)

# ---------------------------------------------------------------- FoldX
print("\nFOLDX MUTATION STRINGS")
import run_foldx as FX                                             # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    class Args:
        pairs = "benchmark_test.tsv"
        structures = str(STRUCTS)
        limit = N
        dry_run_dir = tmp
    rc = FX.dry_run(Args())
    check("dry run reports no mismatches", rc, 0)
    files = sorted(pathlib.Path(tmp).glob("*.txt"))
    idx = df.set_index("pair_id")
    bad = 0
    for f in files:
        row = idx.loc[f.stem]
        want = f"{row.wt_aa}A{int(row.seq_index) + 1}{row.mut_aa};"
        if f.read_text().strip() != want:
            bad += 1
    check("mutation strings match <WT>A<seqres_index><MUT>", bad, 0)

# ---------------------------------------------------------------- MODELLER
print("\nMODELLER SELECTIONS")
import run_modeller as MD_                                         # noqa: E402

rc = MD_.dry_run(ROOT / "data" / "benchmark_test.tsv", STRUCTS, N)
check("every selection resolves to the expected residue", rc, 0)

# ---------------------------------------------------------------- OpenMM
print("\nOPENMM CHAIN SPLITTING")
import run_md_openmm as MDO                                        # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    t = pathlib.Path(tmp)
    # a contiguous chain must stay one segment; a gapped one must be split
    contiguous = "\n".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
        f"{i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        for i in range(1, 11))
    (t / "a.pdb").write_text(contiguous + "\n")
    check("contiguous chain -> 1 segment",
          MDO.split_chain_at_gaps(t / "a.pdb", t / "a_out.pdb"), 1)

    gapped = "\n".join(
        f"ATOM  {n:5d}  CA  ALA A{r:4d}    "
        f"{r:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        for n, r in enumerate([1, 2, 3, 20, 21, 40], start=1))
    (t / "b.pdb").write_text(gapped + "\n")
    check("two gaps -> 3 segments",
          MDO.split_chain_at_gaps(t / "b.pdb", t / "b_out.pdb"), 3)
    chains = {line[21] for line in (t / "b_out.pdb").read_text().splitlines()
              if line.startswith("ATOM")}
    check("segments get distinct chain ids", sorted(chains), ["A", "B", "C"])

print(f"\n==== {ok} checks passed, {fail} failed ====")
sys.exit(1 if fail else 0)
