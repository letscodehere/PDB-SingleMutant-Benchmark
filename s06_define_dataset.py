"""
Stage 6 -- Final dataset definition, redundancy control and splits.

Three decisions are made here, all of them about *bias* rather than quality.

1. Mutation-level de-duplication.  The same substitution in the same protein is
   often deposited many times (different crystal forms, ligands, years).  We
   keep one pair per (UniProt accession, mutation) and prefer the pair with the
   best combined resolution, so no single substitution is scored repeatedly.

2. Per-protein capping for the benchmark set.  A handful of proteins dominate
   the mutational literature (staphylococcal nuclease, SARS-CoV-2 Mpro,
   beta-lactamase, T4 lysozyme).  Left uncapped they would contribute hundreds
   of pairs each and the benchmark would measure performance *on those
   proteins* rather than on protein mutations in general.  The benchmark set
   therefore admits at most MAX_PER_PROTEIN pairs per accession, chosen to
   diversify the substitution type and the burial of the site.

3. Grouped dev/test split.  Splitting is by UniProt accession, not by pair, so
   that the rotamer library harvested from the development split never contains
   side chains from a protein that is later scored in the test split.  A random
   pair-level split would leak: the same protein would appear on both sides.

Also emits a `strict` flag marking pairs whose wild-type and mutant entries have
identical ligand composition and >=0.95 coverage; those support a sensitivity
analysis separating genuine mutation-induced change from ligand-induced change.

Outputs: data/dataset_pairs.tsv (full, released dataset)
         data/benchmark_test.tsv, data/benchmark_dev.tsv
         results/dataset_composition.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
DATA = ROOT / "data"
RESULTS = ROOT / "results"

MAX_PER_PROTEIN = 10
DEV_FRACTION = 0.30
SEED = 20260207


def dedupe_mutations(df: pd.DataFrame) -> pd.DataFrame:
    """One pair per (accession, mutation); best combined resolution wins."""
    df = df.copy()
    df["_res_sum"] = df["wt_resolution"].astype(float) + df["mut_resolution"].astype(float)
    df = df.sort_values(["uniprot", "mutation_uniprot", "_res_sum", "pair_id"])
    out = df.drop_duplicates(subset=["uniprot", "mutation_uniprot"], keep="first")
    return out.drop(columns="_res_sum")


def cap_per_protein(df: pd.DataFrame, cap: int, rng: np.random.Generator
                    ) -> pd.DataFrame:
    """Keep <= cap pairs per accession, spreading over substitution type and burial."""
    keep = []
    for acc, grp in df.groupby("uniprot", sort=True):
        if len(grp) <= cap:
            keep.append(grp)
            continue
        g = grp.copy()
        # stratify by (wt_aa, mut_aa) class and burial tercile, then round-robin
        g["_burial"] = pd.qcut(g["rsa_wt_site"].rank(method="first"),
                               q=min(3, len(g)), labels=False, duplicates="drop")
        g["_key"] = g["wt_aa"].astype(str) + g["mut_aa"].astype(str)
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        picked: list[int] = []
        seen_key: set = set()
        seen_cell: set = set()
        # first pass: maximise diversity of substitution type and burial
        for idx, row in g.iterrows():
            if len(picked) >= cap:
                break
            cell = (row["_key"], row["_burial"])
            if row["_key"] in seen_key and cell in seen_cell:
                continue
            picked.append(idx)
            seen_key.add(row["_key"])
            seen_cell.add(cell)
        # second pass: fill the remaining slots arbitrarily but deterministically
        for idx in g.index:
            if len(picked) >= cap:
                break
            if idx not in picked:
                picked.append(idx)
        keep.append(grp.loc[picked])
    return pd.concat(keep).sort_values("pair_id")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated", default="pairs_annotated.tsv")
    ap.add_argument("--cap", type=int, default=MAX_PER_PROTEIN)
    ap.add_argument("--max-test-pairs", type=int, default=0,
                    help="0 = use the whole capped test split")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    raw = pd.read_csv(INTERIM / args.annotated, sep="\t")
    passing = raw[raw["qc"] == "pass"].copy()
    print(f"[s06] {len(raw)} annotated pairs, {len(passing)} passed structural QC")

    passing["strict"] = ((passing["ligand_match"] == 1)
                         & (passing["coverage"] >= 0.95)).astype(int)

    full = dedupe_mutations(passing)
    print(f"[s06] {len(full)} pairs after mutation-level de-duplication "
          f"({full['uniprot'].nunique()} proteins)")

    full_path = DATA / "dataset_pairs.tsv"
    full.to_csv(full_path, sep="\t", index=False)
    print(f"[s06] full dataset -> {full_path}")

    # grouped split by accession
    accs = np.array(sorted(full["uniprot"].unique()))
    rng.shuffle(accs)
    n_dev = int(round(DEV_FRACTION * len(accs)))
    dev_accs = set(accs[:n_dev].tolist())
    full = full.copy()
    full["split"] = np.where(full["uniprot"].isin(dev_accs), "dev", "test")

    dev = full[full["split"] == "dev"]
    test_all = full[full["split"] == "test"]
    bench_test = cap_per_protein(test_all, args.cap, rng)
    bench_dev = cap_per_protein(dev, args.cap, rng)

    # Runtime control only.  Scoring every method on every test pair costs
    # roughly a CPU-second per (pair, method); if the capped test split is
    # larger than needed for stable statistics we subsample it, stratified by
    # protein so the protein-level composition is preserved.  The full capped
    # split is still written, so the subsample is reproducible and reversible.
    if args.max_test_pairs and len(bench_test) > args.max_test_pairs:
        bench_test.to_csv(DATA / "benchmark_test_full.tsv", sep="\t", index=False)
        frac = args.max_test_pairs / len(bench_test)
        parts = []
        for _acc, grp in bench_test.groupby("uniprot", sort=True):
            k = max(1, int(round(frac * len(grp))))
            parts.append(grp.sample(n=min(k, len(grp)),
                                    random_state=int(rng.integers(1 << 31))))
        sub = pd.concat(parts).sort_values("pair_id")
        if len(sub) > args.max_test_pairs:
            sub = sub.sample(n=args.max_test_pairs,
                             random_state=SEED).sort_values("pair_id")
        print(f"[s06] subsampled benchmark_test {len(bench_test)} -> {len(sub)} "
              f"pairs for runtime (full split kept in benchmark_test_full.tsv)")
        bench_test = sub

    bench_test.to_csv(DATA / "benchmark_test.tsv", sep="\t", index=False)
    bench_dev.to_csv(DATA / "benchmark_dev.tsv", sep="\t", index=False)
    print(f"[s06] dev: {len(dev)} pairs / {dev['uniprot'].nunique()} proteins "
          f"-> capped benchmark_dev {len(bench_dev)}")
    print(f"[s06] test: {len(test_all)} pairs / {test_all['uniprot'].nunique()} "
          f"proteins -> capped benchmark_test {len(bench_test)}")

    composition = {
        "pairs_passing_qc": int(len(passing)),
        "pairs_after_dedup": int(len(full)),
        "proteins": int(full["uniprot"].nunique()),
        "dev_pairs": int(len(dev)), "dev_proteins": int(dev["uniprot"].nunique()),
        "test_pairs": int(len(test_all)),
        "test_proteins": int(test_all["uniprot"].nunique()),
        "benchmark_test_pairs": int(len(bench_test)),
        "benchmark_test_proteins": int(bench_test["uniprot"].nunique()),
        "benchmark_dev_pairs": int(len(bench_dev)),
        "strict_fraction_full": float(full["strict"].mean()),
        "max_per_protein": args.cap,
        "dev_fraction_of_proteins": DEV_FRACTION,
        "seed": SEED,
    }
    (RESULTS / "dataset_composition.json").write_text(
        json.dumps(composition, indent=2), encoding="utf-8")
    print("[s06]", json.dumps(composition, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
