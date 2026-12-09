"""
Stage 10 -- Dataset statistics, benchmark statistics and figures.

Produces every number and figure quoted in the report:

  results/tables/dataset_*.csv        dataset composition and structure stats
  results/tables/benchmark_*.csv      per-method results, with CIs and tests
  results/figures/*.png               figures 1-5

Statistical choices
-------------------
* Central tendency is reported as the median with a bootstrap 95% CI, because
  every error distribution here is strongly right-skewed (most mutations barely
  move anything; a tail moves a lot).  Means are reported alongside for
  comparability with the literature, not as the primary statistic.
* Methods are compared with the Wilcoxon signed-rank test on *paired* per-pair
  errors, since all methods predict the same pairs.  Holm correction is applied
  across the pairwise comparisons within each metric family.
* The headline comparison for every method is against the `null_wt` control.
  A method is only credited with modelling the mutation if it beats returning
  the wild type unchanged.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"

RNG = np.random.default_rng(20260207)
N_BOOT = 2000

AA_ORDER = list("AVLIMFWYGPSTCNQHKRDE")
AA_CLASS = {
    **{a: "hydrophobic" for a in "AVLIMFC"},
    **{a: "aromatic" for a in "FWY"},
    **{a: "polar" for a in "STNQH"},
    **{a: "charged" for a in "KRDE"},
    **{a: "special" for a in "GP"},
}
# aromatic overrides hydrophobic for F
AA_CLASS.update({"F": "aromatic"})

def save_fig(fig, name: str) -> None:
    """Write every figure twice: PNG for the repository, PDF for the report.

    The PNG is what the Word report embeds and what renders in the README; the
    PDF is the vector copy, which stays sharp at any zoom and in print.
    """
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    # mirror the vector copy next to the report, as s13 does, so report/figures
    # holds every figure the document embeds
    report_figs = ROOT / "report" / "figures"
    if report_figs.exists():
        fig.savefig(report_figs / f"{name}.pdf", bbox_inches="tight")


plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
PALETTE = ["#4C6EF5", "#F76707", "#2F9E44", "#AE3EC9", "#F08C00",
           "#1098AD", "#E03131", "#5C940D"]


# --------------------------------------------------------------------------- #
# statistics helpers
# --------------------------------------------------------------------------- #

def boot_ci(x: np.ndarray, stat=np.median, n: int = N_BOOT,
            alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    point = float(stat(x))
    if len(x) < 3:
        return (point, np.nan, np.nan)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    draws = stat(x[idx], axis=1)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def holm(pvals: dict[tuple, float]) -> dict[tuple, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """Returns (statistic, p, n_used); two-sided, zero-difference pairs dropped."""
    from scipy import stats
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    d = a - b
    nz = d != 0
    if nz.sum() < 6:
        return (np.nan, np.nan, int(nz.sum()))
    res = stats.wilcoxon(a[nz], b[nz], zero_method="wilcox",
                         alternative="two-sided")
    return (float(res.statistic), float(res.pvalue), int(nz.sum()))


# --------------------------------------------------------------------------- #
# dataset analysis
# --------------------------------------------------------------------------- #

def dataset_analysis(full: pd.DataFrame) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    num_cols = ["seq_len", "wt_resolution", "mut_resolution", "wt_rfree",
                "mut_rfree", "coverage", "ca_rmsd", "tm_score", "lddt_pair",
                "local_bb_rmsd_global_frame", "local_bb_rmsd_local_frame",
                "local_allatom_rmsd_global_frame", "cb_displacement",
                "ca_displacement_site", "rsa_wt_site", "n_neighbours_8A"]
    desc = full[[c for c in num_cols if c in full]].describe(
        percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    desc.to_csv(TABLES / "dataset_numeric_summary.csv")
    summary["n_pairs"] = int(len(full))
    summary["n_proteins"] = int(full["uniprot"].nunique())
    summary["n_wt_entries"] = int(full["wt_entry"].nunique())
    summary["n_mut_entries"] = int(full["mut_entry"].nunique())

    # substitution matrix
    mat = pd.crosstab(full["wt_aa"], full["mut_aa"])
    mat = mat.reindex(index=AA_ORDER, columns=AA_ORDER, fill_value=0)
    mat.to_csv(TABLES / "dataset_substitution_matrix.csv")

    # composition tables
    full = full.copy()
    full["wt_class"] = full["wt_aa"].map(AA_CLASS)
    full["mut_class"] = full["mut_aa"].map(AA_CLASS)
    full["burial"] = pd.cut(full["rsa_wt_site"],
                            bins=[-0.01, 0.10, 0.25, 0.50, 10.0],
                            labels=["core (<0.10)", "boundary (0.10-0.25)",
                                    "partly exposed (0.25-0.50)",
                                    "exposed (>0.50)"])
    for col, name in (("wt_aa", "wt_residue"), ("mut_aa", "mut_residue"),
                      ("ss_wt_site", "secondary_structure"),
                      ("burial", "burial"), ("wt_class", "wt_class"),
                      ("mut_class", "mut_class")):
        vc = full[col].value_counts(dropna=False).rename("n").to_frame()
        vc["fraction"] = (vc["n"] / len(full)).round(4)
        vc.to_csv(TABLES / f"dataset_composition_{name}.csv")

    summary["substitution_classes"] = {
        f"{a}->{b}": int(n) for (a, b), n in
        full.groupby(["wt_class", "mut_class"], observed=True)
        .size().sort_values(ascending=False).head(8).items()}
    summary["ss_distribution"] = {
        str(k): float(v) for k, v in full["ss_wt_site"].value_counts(
            normalize=True).round(4).items()}
    summary["burial_distribution"] = {
        str(k): float(v) for k, v in full["burial"].value_counts(
            normalize=True).round(4).items()}
    summary["volume_change"] = {
        "larger": int((full["mut_aa"].map(_volume)
                       > full["wt_aa"].map(_volume)).sum()),
        "smaller": int((full["mut_aa"].map(_volume)
                        < full["wt_aa"].map(_volume)).sum()),
    }
    for m in ("ca_rmsd", "tm_score", "lddt_pair",
              "local_bb_rmsd_global_frame", "cb_displacement"):
        if m in full:
            p, lo, hi = boot_ci(full[m].values)
            summary[f"pair_{m}_median"] = round(p, 4)
            summary[f"pair_{m}_ci"] = [round(lo, 4), round(hi, 4)]
    summary["fraction_ca_rmsd_below_1A"] = round(
        float((full["ca_rmsd"] < 1.0).mean()), 4)
    summary["fraction_strict"] = round(float(full["strict"].mean()), 4)
    summary["pairs_per_protein_max"] = int(
        full["uniprot"].value_counts().max())
    return summary, full


# Zamyatnin residue volumes, A^3
_VOL = {"A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
        "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
        "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
        "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0}


def _volume(aa: str) -> float:
    return _VOL.get(aa, np.nan)


# --------------------------------------------------------------------------- #
# benchmark analysis
# --------------------------------------------------------------------------- #

PRIMARY = [
    ("site_sc_rmsd", "Mutated side-chain RMSD (A)", "lower"),
    ("chi1_error", "chi1 error (deg)", "lower"),
    ("chi1_correct", "chi1 within 40 deg (fraction)", "higher"),
    ("site_sc_complete", "Side chain fully built (fraction)", "higher"),
    ("local_allatom_rmsd", "Local all-atom RMSD, 8 A shell (A)", "lower"),
    ("local_bb_rmsd", "Local backbone RMSD, 8 A shell (A)", "lower"),
    ("ca_rmsd", "Global CA RMSD (A)", "lower"),
    ("tm_score", "TM-score", "higher"),
    ("lddt", "all-atom lDDT", "higher"),
]

# Binary / proportion metrics: summarise by the mean (a success rate), since
# the median of a 0/1 variable carries no information.
PROPORTION_METRICS = {"chi1_correct", "site_sc_complete", "site_identity_ok"}

# a method covering at least this fraction of the test split counts as fully
# evaluated; anything less is reported on its own subset instead
FULL_COVERAGE = 0.90

# the fewest like-for-like pairs a partial-coverage method is reported on; its
# n and confidence interval are always shown, so a small subset is informative
# rather than misleading, whereas dropping the method hides it entirely
MIN_SUBSET_PAIRS = 12

# Canonical presentation order: the null baseline first, then the baselines in
# increasing sophistication, then the backbone-dependent variants beside the
# counterparts they are controls for, then the sampling methods, then oracles.
CANON_ORDER = ("null_wt", "graft_modal", "graft_bbdep", "graft_wt_chi",
               "rotamer_scan", "rotamer_scan_bb", "rotamer_scan_solv",
               "rotamer_repack", "md_min", "md_relax", "oracle_rotamer")


def benchmark_analysis(scores: pd.DataFrame) -> dict:
    scores = scores[scores["status"] == "ok"].copy()
    methods = sorted(scores["method"].unique())
    n_test_pairs = int(scores["pair_id"].nunique())
    out: dict = {"methods": methods, "n_pairs_scored": n_test_pairs}

    # Some methods are far more expensive than others and are run on a random
    # subset of the test split rather than all of it.  They must not be allowed
    # to shrink the matched subset used for the main comparison, so coverage is
    # measured and the two groups are handled separately.  Pairs are drawn in a
    # seeded random order by the runners, so a partial method's subset is a
    # random sample of the test split, not a biased prefix.
    coverage = {m: scores.loc[scores["method"] == m, "pair_id"].nunique()
                / max(n_test_pairs, 1) for m in methods}
    out["method_coverage"] = {m: round(c, 4) for m, c in coverage.items()}
    full_methods = [m for m in methods if coverage[m] >= FULL_COVERAGE]
    partial_methods = [m for m in methods if coverage[m] < FULL_COVERAGE]
    out["full_coverage_methods"] = full_methods
    out["partial_coverage_methods"] = partial_methods

    rows = []
    for metric, label, direction in PRIMARY:
        if metric not in scores:
            continue
        is_prop = metric in PROPORTION_METRICS
        for m in methods:
            v = scores.loc[scores["method"] == m, metric].values
            mean, mlo, mhi = boot_ci(v, stat=np.mean)
            if is_prop:
                med, lo, hi = mean, mlo, mhi
            else:
                med, lo, hi = boot_ci(v)
            rows.append({
                "metric": metric, "label": label, "better": direction,
                "method": m, "n": int(np.isfinite(v.astype(float)).sum()),
                "headline_statistic": "mean" if is_prop else "median",
                "median": round(med, 4), "median_ci_lo": round(lo, 4),
                "median_ci_hi": round(hi, 4), "mean": round(mean, 4),
                "mean_ci_lo": round(mlo, 4), "mean_ci_hi": round(mhi, 4),
            })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "benchmark_per_method.csv", index=False)

    # paired tests, per metric, Holm-corrected within metric
    test_rows = []
    wide_cache = {}
    for metric, _label, _d in PRIMARY:
        if metric not in scores:
            continue
        wide = scores.pivot_table(index="pair_id", columns="method",
                                  values=metric, aggfunc="first")
        wide_cache[metric] = wide
        raw = {}
        for a, b in itertools.combinations(methods, 2):
            if a not in wide or b not in wide:
                continue
            _s, p, n = wilcoxon_paired(wide[a].values, wide[b].values)
            if np.isfinite(p):
                raw[(a, b)] = p
                test_rows.append({"metric": metric, "method_a": a,
                                  "method_b": b, "n_pairs": n, "p_raw": p,
                                  "median_a": float(np.nanmedian(wide[a])),
                                  "median_b": float(np.nanmedian(wide[b]))})
        adj = holm(raw)
        for r in test_rows:
            if r["metric"] == metric and (r["method_a"], r["method_b"]) in adj:
                r["p_holm"] = adj[(r["method_a"], r["method_b"])]
    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["significant_0.05"] = tests["p_holm"] < 0.05
        tests.to_csv(TABLES / "benchmark_pairwise_tests.csv", index=False)

    # Matched-subset comparison.  Methods differ in how often they build a
    # complete side chain, so the per-method tables above are computed on
    # different subsets of pairs and their medians are not strictly comparable.
    # Here every method is scored on the pairs where *all* of them produced a
    # complete side chain, which is the only like-for-like comparison.
    # `null_wt` is excluded from the intersection: it does not build side
    # chains at all, so requiring it to be "complete" would restrict the subset
    # to targets whose side chain is a subset of the wild type's -- Gly, Ala and
    # other truncations -- where every method here returns the same answer by
    # construction and the comparison is vacuous.  Those truncating mutations
    # are reported separately below.  Gly/Ala targets are also dropped, since
    # they have no rotamer to choose.
    # Only fully evaluated methods define the intersection, so that a method
    # run on a subset for cost reasons cannot shrink it.
    predictive = [m for m in full_methods if m != "null_wt"]
    sc_wide = scores.pivot_table(index="pair_id", columns="method",
                                 values="site_sc_complete", aggfunc="first")
    cols = [m for m in predictive if m in sc_wide]
    nontrivial = set(scores.loc[~scores["mut_aa"].isin(["G", "A"]), "pair_id"])
    common = [p for p in sc_wide.index[(sc_wide[cols] == 1).all(axis=1)]
              if p in nontrivial]
    out["matched_subset_n_pairs"] = int(len(common))
    out["matched_subset_definition"] = (
        "pairs where every predictive method built a complete side chain, "
        "excluding Gly/Ala targets and excluding null_wt from the intersection")

    # Truncating mutations, where the null baseline is itself a complete answer.
    trunc = scores[(scores["method"] == "null_wt")
                   & (scores["site_sc_complete"] == 1)]
    out["truncating_mutations"] = {
        "n_pairs": int(trunc["pair_id"].nunique()),
        "null_wt_median_site_sc_rmsd": round(
            float(np.nanmedian(trunc["site_sc_rmsd"])), 4),
        "top_targets": {str(k): int(v) for k, v in
                        trunc["mut_aa"].value_counts().head(6).items()},
    }

    if len(common) >= 30:
        matched = scores[scores["pair_id"].isin(set(common))
                         & scores["method"].isin(predictive)]
        methods_m = predictive
        rows_m = []
        for metric, label, direction in PRIMARY:
            if metric not in matched:
                continue
            is_prop = metric in PROPORTION_METRICS
            for m in methods_m:
                v = matched.loc[matched["method"] == m, metric].values
                stat = np.mean if is_prop else np.median
                p, lo, hi = boot_ci(v, stat=stat)
                rows_m.append({"metric": metric, "label": label,
                               "better": direction, "method": m,
                               "n": int(np.isfinite(v.astype(float)).sum()),
                               "statistic": "mean" if is_prop else "median",
                               "value": round(p, 4),
                               "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
        pd.DataFrame(rows_m).to_csv(
            TABLES / "benchmark_matched_subset.csv", index=False)
        out["matched_subset_site_sc_rmsd_median"] = {
            m: round(float(np.nanmedian(
                matched.loc[matched["method"] == m, "site_sc_rmsd"])), 4)
            for m in methods_m}
        out["matched_subset_chi1_accuracy"] = {
            m: round(float(np.nanmean(
                matched.loc[matched["method"] == m, "chi1_correct"])), 4)
            for m in methods_m}

    # Partial-coverage methods, each on its own subset.  A method run on 7% of
    # the test split cannot be compared with one run on all of it by reading
    # two medians off different tables, so every comparison here is restricted
    # to the pairs the expensive method actually covers and every other method
    # is re-scored on exactly those pairs.
    partial_rows = []
    for pm in partial_methods:
        pm_pairs = set(scores.loc[scores["method"] == pm, "pair_id"])
        group = [pm] + [m for m in full_methods if m != pm]
        sub = scores[scores["pair_id"].isin(pm_pairs)
                     & scores["method"].isin(group)]
        # like-for-like: complete side chains from every compared predictive
        # method, Gly/Ala targets dropped, exactly as for the main subset
        comp = sub.pivot_table(index="pair_id", columns="method",
                               values="site_sc_complete", aggfunc="first")
        cols_p = [m for m in group if m != "null_wt" and m in comp]
        keep = {p for p in comp.index[(comp[cols_p] == 1).all(axis=1)]
                if p in nontrivial}
        sub = sub[sub["pair_id"].isin(keep)]
        # Reported down to a small subset, because omitting an expensive method
        # entirely is worse than reporting it with its n and a wide interval;
        # every such comparison carries its own n in the table and the figure.
        if len(keep) < MIN_SUBSET_PAIRS:
            print(f"[s10] {pm}: only {len(keep)} comparable pairs, skipping")
            continue
        for metric, label, direction in PRIMARY:
            if metric not in sub:
                continue
            is_prop = metric in PROPORTION_METRICS
            for m in group:
                v = sub.loc[sub["method"] == m, metric].values
                if len(v) == 0:
                    continue
                p, lo, hi = boot_ci(v, stat=np.mean if is_prop else np.median)
                partial_rows.append({
                    "subset": pm, "n_subset_pairs": len(keep), "metric": metric,
                    "label": label, "better": direction, "method": m,
                    "n": int(np.isfinite(v.astype(float)).sum()),
                    "statistic": "mean" if is_prop else "median",
                    "value": round(p, 4), "ci_lo": round(lo, 4),
                    "ci_hi": round(hi, 4)})
        out.setdefault("partial_subsets", {})[pm] = {
            "n_covered_pairs": len(pm_pairs),
            "n_comparable_pairs": len(keep),
            "coverage_of_test_split": round(coverage[pm], 4),
            "site_sc_rmsd_median": {
                m: round(float(np.nanmedian(
                    sub.loc[sub["method"] == m, "site_sc_rmsd"])), 4)
                for m in group},
            "chi1_accuracy": {
                m: round(float(np.nanmean(
                    sub.loc[sub["method"] == m, "chi1_correct"])), 4)
                for m in group},
        }
    if partial_rows:
        pd.DataFrame(partial_rows).to_csv(
            TABLES / "benchmark_partial_subsets.csv", index=False)

    # stratified results: burial and substitution direction
    if "rsa_wt_site" in scores:
        scores["burial"] = pd.cut(
            scores["rsa_wt_site"], bins=[-0.01, 0.10, 0.25, 0.50, 10.0],
            labels=["core", "boundary", "partly exposed", "exposed"])
        strat = (scores.groupby(["method", "burial"], observed=True)
                 .agg(n=("site_sc_rmsd", "size"),
                      median_sc_rmsd=("site_sc_rmsd", "median"),
                      chi1_acc=("chi1_correct", "mean"))
                 .reset_index())
        strat.to_csv(TABLES / "benchmark_by_burial.csv", index=False)

    scores["size_change"] = np.sign(
        scores["mut_aa"].map(_volume) - scores["wt_aa"].map(_volume))
    strat2 = (scores.groupby(["method", "size_change"], observed=True)
              .agg(n=("site_sc_rmsd", "size"),
                   median_sc_rmsd=("site_sc_rmsd", "median"),
                   chi1_acc=("chi1_correct", "mean")).reset_index())
    strat2.to_csv(TABLES / "benchmark_by_size_change.csv", index=False)

    # per-protein medians, to show results are not driven by a few proteins
    per_prot = (scores.groupby(["method", "uniprot"], observed=True)
                .agg(median_sc_rmsd=("site_sc_rmsd", "median"),
                     n=("site_sc_rmsd", "size")).reset_index())
    per_prot.to_csv(TABLES / "benchmark_per_protein.csv", index=False)
    prot_level = (per_prot.groupby("method")["median_sc_rmsd"]
                  .median().round(4).to_dict())
    out["protein_level_median_sc_rmsd"] = prot_level

    # Comparison against the null baseline, respecting metric direction and
    # reporting ties explicitly.  Ties are the substantive result for backbone
    # metrics: every method here keeps the wild-type backbone, so it *must* tie
    # the null baseline on them, which is exactly why those metrics cannot
    # discriminate mutant-structure prediction methods.
    for metric, _label, direction in PRIMARY:
        if metric not in wide_cache or "null_wt" not in wide_cache[metric]:
            continue
        w = wide_cache[metric]
        verdict = {}
        for m in methods:
            if m == "null_wt" or m not in w:
                continue
            ok = np.isfinite(w[m]) & np.isfinite(w["null_wt"])
            if not ok.sum():
                continue
            a = w.loc[ok, m].values
            b = w.loc[ok, "null_wt"].values
            tied = np.isclose(a, b, rtol=0, atol=1e-6)
            better = (a > b) if direction == "higher" else (a < b)
            better = better & ~tied
            verdict[m] = {
                "n": int(ok.sum()),
                "better": round(float(better.mean()), 4),
                "tied": round(float(tied.mean()), 4),
                "worse": round(float((~better & ~tied).mean()), 4),
            }
        out[f"vs_null_{metric}"] = verdict
    return out, scores, wide_cache


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def fig_dataset(full: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))

    # Panels a and b: a small number of pairs differ by tens of angstroms
    # (domain motions, alternative crystal forms).  The axis is clipped at the
    # 99th percentile so the bulk of the distribution is legible; the clipped
    # tail is stated in the panel rather than hidden.
    ax = axes[0, 0]
    v = full["ca_rmsd"].dropna()
    hi = float(v.quantile(0.99))
    ax.hist(v[v <= hi], bins=60, color=PALETTE[0],
            edgecolor="white", linewidth=0.3)
    ax.axvline(v.median(), color=PALETTE[6], lw=1.4,
               label=f"median {v.median():.2f} A")
    ax.set_xlim(0, hi)
    ax.set_xlabel("WT-mutant global C$\\alpha$ RMSD (A)")
    ax.set_ylabel("pairs")
    ax.set_title("a  Global change is small", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8,
              title=f"{(v > hi).sum()} pairs > {hi:.1f} A not shown",
              title_fontsize=6.5)

    ax = axes[0, 1]
    v = full["local_bb_rmsd_global_frame"].dropna()
    hi = float(v.quantile(0.99))
    ax.hist(v[v <= hi], bins=60, color=PALETTE[2], edgecolor="white",
            linewidth=0.3)
    ax.axvline(v.median(), color=PALETTE[6], lw=1.4,
               label=f"median {v.median():.2f} A")
    ax.set_xlim(0, hi)
    ax.set_xlabel("local backbone RMSD, 8 A shell (A)")
    ax.set_ylabel("pairs")
    ax.set_title("b  Local backbone change", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 2]
    ax.hist(full["rsa_wt_site"].dropna(), bins=40, color=PALETTE[3],
            edgecolor="white", linewidth=0.3)
    ax.set_xlabel("relative SASA of mutated site (WT)")
    ax.set_ylabel("pairs")
    ax.set_title("c  Site burial", loc="left", fontweight="bold")

    ax = axes[1, 0]
    res = pd.concat([full["wt_resolution"], full["mut_resolution"]])
    ax.hist(res.dropna(), bins=40, color=PALETTE[5], edgecolor="white",
            linewidth=0.3)
    ax.set_xlabel("resolution (A)")
    ax.set_ylabel("structures")
    ax.set_title("d  Resolution", loc="left", fontweight="bold")

    ax = axes[1, 1]
    counts = full["uniprot"].value_counts()
    ax.hist(counts.values, bins=range(1, int(counts.max()) + 2),
            color=PALETTE[1], edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("pairs contributed per protein")
    ax.set_ylabel("proteins (log)")
    ax.set_title("e  Redundancy", loc="left", fontweight="bold")

    ax = axes[1, 2]
    sub = full.dropna(subset=["rsa_wt_site", "ca_rmsd"])
    ax.scatter(sub["rsa_wt_site"], sub["ca_rmsd"], s=4, alpha=0.25,
               color=PALETTE[0], linewidths=0)
    ax.set_xlabel("relative SASA of site")
    ax.set_ylabel("global C$\\alpha$ RMSD (A)")
    ax.set_ylim(0, min(3.0, float(sub["ca_rmsd"].quantile(0.995))))
    ax.set_title("f  Burial vs global change", loc="left", fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "fig1_dataset_overview")
    plt.close(fig)


def fig_substitution_matrix(full: pd.DataFrame) -> None:
    mat = pd.crosstab(full["wt_aa"], full["mut_aa"])
    mat = mat.reindex(index=AA_ORDER, columns=AA_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    data = mat.values.astype(float)
    im = ax.imshow(np.log10(data + 1), cmap="magma_r", aspect="equal")
    ax.set_xticks(range(len(AA_ORDER)), AA_ORDER, fontsize=7)
    ax.set_yticks(range(len(AA_ORDER)), AA_ORDER, fontsize=7)
    ax.set_xlabel("mutant residue")
    ax.set_ylabel("wild-type residue")
    ax.set_title(f"Substitutions represented (n = {int(data.sum()):,})",
                 loc="left", fontweight="bold")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.set_label("$\\log_{10}(count+1)$")
    fig.tight_layout()
    save_fig(fig, "fig2_substitution_matrix")
    plt.close(fig)


def full_coverage_methods(scores: pd.DataFrame) -> list[str]:
    """Methods evaluated on (nearly) the whole test split.

    Expensive methods are run on a seeded random subset, so they are reported
    separately rather than mixed into comparisons whose other entries cover
    every pair.
    """
    n = max(scores["pair_id"].nunique(), 1)
    return [m for m in sorted(scores["method"].unique())
            if scores.loc[scores["method"] == m, "pair_id"].nunique() / n
            >= FULL_COVERAGE]


def matched_frame(scores: pd.DataFrame) -> tuple[pd.DataFrame, list[str], int]:
    """Side-chain metrics restricted to a like-for-like comparison.

    Keeps only pairs where every side-chain-building method produced a complete
    side chain, drops Gly/Ala targets (no rotamer to choose), and drops the
    null baseline, which does not build side chains and is therefore defined on
    a different, easier subset.  Plotting all methods together without this
    restriction makes the null baseline appear the most accurate.

    Methods run on only part of the test split are excluded here too: including
    one would shrink the intersection to its subset and change what every other
    curve in the figure is measured on.  They are plotted separately.
    """
    predictive = [m for m in full_coverage_methods(scores) if m != "null_wt"]
    wide = scores.pivot_table(index="pair_id", columns="method",
                              values="site_sc_complete", aggfunc="first")
    cols = [m for m in predictive if m in wide]
    nontrivial = set(scores.loc[~scores["mut_aa"].isin(["G", "A"]), "pair_id"])
    keep = {p for p in wide.index[(wide[cols] == 1).all(axis=1)]
            if p in nontrivial}
    sub = scores[scores["pair_id"].isin(keep)
                 & scores["method"].isin(predictive)]
    return sub, predictive, len(keep)


def fig_benchmark(scores: pd.DataFrame, table: pd.DataFrame) -> None:
    # partial-coverage methods get their own figure; mixing them in would label
    # a panel "all test pairs" while one box was drawn from a subset
    methods = full_coverage_methods(scores)
    order = ([m for m in CANON_ORDER if m in methods]
             + [m for m in methods if m not in CANON_ORDER])
    colours = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(order)}

    sub, predictive, n_matched = matched_frame(scores)
    order_p = [m for m in order if m in predictive]

    # Side-chain panels use the matched subset (same pairs for every method);
    # backbone/global panels use all pairs, where every method is defined.
    panels = [("site_sc_rmsd", "mutated side-chain RMSD (A)", True),
              ("chi1_error", "$\\chi_1$ error (deg)", True),
              ("local_allatom_rmsd", "local all-atom RMSD (A)", False),
              ("ca_rmsd", "global C$\\alpha$ RMSD (A)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, (metric, label, use_matched) in zip(axes, panels):
        if metric not in scores:
            ax.axis("off")
            continue
        src = sub if use_matched else scores
        names = order_p if use_matched else order
        data = [src.loc[src["method"] == m, metric].dropna().values
                for m in names]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                        widths=0.6, medianprops={"color": "black", "lw": 1.2})
        for patch, m in zip(bp["boxes"], names):
            patch.set_facecolor(colours[m])
            patch.set_alpha(0.75)
            patch.set_linewidth(0.4)
        ax.set_xticks(range(1, len(names) + 1),
                      [m.replace("_", "\n") for m in names], fontsize=7)
        ax.set_ylabel(label)
        ax.set_title("matched subset" if use_matched else "all test pairs",
                     loc="right", fontsize=7, color="#666666")
    fig.suptitle("Benchmark: distribution of per-pair error — side-chain "
                 "metrics discriminate, backbone metrics do not",
                 x=0.005, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_fig(fig, "fig3_benchmark_boxplots")
    plt.close(fig)

    # Cumulative success curves, on the matched subset so that every curve is
    # drawn from the same pairs.
    sub, predictive, n_matched = matched_frame(scores)
    order_p = [m for m in order if m in predictive]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    for m in order_p:
        v = np.sort(sub.loc[sub["method"] == m, "site_sc_rmsd"].dropna().values)
        if len(v) == 0:
            continue
        ls = "--" if m.startswith("oracle") else "-"
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=1.6, ls=ls,
                color=colours[m], label=m)
    ax.set_xlim(0, 4)
    ax.set_xlabel("mutated side-chain RMSD threshold (A)")
    ax.set_ylabel("fraction of mutations below threshold")
    ax.set_title(f"a  Side-chain accuracy (n = {n_matched} matched pairs)",
                 loc="left", fontweight="bold", fontsize=9)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    for m in order_p:
        v = np.sort(sub.loc[sub["method"] == m, "chi1_error"].dropna().values)
        if len(v) == 0:
            continue
        ls = "--" if m.startswith("oracle") else "-"
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=1.6, ls=ls,
                color=colours[m], label=m)
    ax.axvline(40, color="black", ls=":", lw=1.0)
    ax.set_xlim(0, 180)
    ax.set_xlabel("$\\chi_1$ error threshold (deg)")
    ax.set_ylabel("fraction below threshold")
    ax.set_title("b  $\\chi_1$ accuracy (dotted: 40 deg)", loc="left",
                 fontweight="bold", fontsize=9)
    fig.text(0.5, -0.04, "Dashed = oracle (uses the experimental answer; "
             "an upper bound, not a prediction).", ha="center", fontsize=7.5)
    fig.tight_layout()
    save_fig(fig, "fig4_success_curves")
    plt.close(fig)


def fig_partial_subsets(scores: pd.DataFrame) -> None:
    """Expensive methods, each against every other method on its own subset.

    The comparison is only meaningful if every curve is drawn from the same
    pairs, so the cheap methods are re-scored on exactly the pairs the
    expensive method covers rather than read off the full-split table.
    """
    full = full_coverage_methods(scores)
    partial = [m for m in sorted(scores["method"].unique()) if m not in full]
    if not partial:
        return
    nontrivial = set(scores.loc[~scores["mut_aa"].isin(["G", "A"]), "pair_id"])

    fig, axes = plt.subplots(1, 2 * len(partial),
                             figsize=(5.0 * len(partial), 3.6), squeeze=False)
    for j, pm in enumerate(partial):
        group = [pm] + [m for m in full if m != "null_wt"]
        pm_pairs = set(scores.loc[scores["method"] == pm, "pair_id"])
        sub = scores[scores["pair_id"].isin(pm_pairs)
                     & scores["method"].isin(group)]
        comp = sub.pivot_table(index="pair_id", columns="method",
                               values="site_sc_complete", aggfunc="first")
        cols = [m for m in group if m in comp]
        keep = {p for p in comp.index[(comp[cols] == 1).all(axis=1)]
                if p in nontrivial}
        sub = sub[sub["pair_id"].isin(keep)]
        colours = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(group)}

        for k, (metric, xlabel, xmax) in enumerate(
                [("site_sc_rmsd", "mutated side-chain RMSD threshold (A)", 4),
                 ("chi1_error", "$\\chi_1$ error threshold (deg)", 180)]):
            ax = axes[0][2 * j + k]
            for m in group:
                v = np.sort(sub.loc[sub["method"] == m, metric].dropna().values)
                if len(v) == 0:
                    continue
                ls = "--" if m.startswith("oracle") else "-"
                lw = 2.2 if m == pm else 1.3
                ax.plot(v, np.arange(1, len(v) + 1) / len(v), lw=lw, ls=ls,
                        color=colours[m], label=m)
            if metric == "chi1_error":
                ax.axvline(40, color="black", ls=":", lw=1.0)
            ax.set_xlim(0, xmax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("fraction below threshold")
            ax.set_title(f"{'ab'[k]}  {pm} subset (n = {len(keep)})",
                         loc="left", fontweight="bold", fontsize=9)
            if k == 0:
                ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, "fig6_partial_subsets")
    plt.close(fig)


def fig_stratified(scores: pd.DataFrame) -> None:
    if "burial" not in scores:
        return
    methods = full_coverage_methods(scores)
    order = [m for m in CANON_ORDER if m in methods]
    order += [m for m in methods if m not in order]
    cats = ["core", "boundary", "partly exposed", "exposed"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    ax = axes[0]
    width = 0.8 / max(len(order), 1)
    for i, m in enumerate(order):
        vals = [scores.loc[(scores["method"] == m) & (scores["burial"] == c),
                           "site_sc_rmsd"].median() for c in cats]
        ax.bar(np.arange(len(cats)) + i * width, vals, width=width,
               label=m, color=PALETTE[i % len(PALETTE)], alpha=0.85,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(np.arange(len(cats)) + 0.4 - width / 2, cats, fontsize=8)
    ax.set_ylabel("median side-chain RMSD (A)")
    ax.set_title("a  By burial of the mutated site", loc="left",
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    labels = {-1.0: "smaller", 0.0: "equal", 1.0: "larger"}
    cats2 = [-1.0, 0.0, 1.0]
    for i, m in enumerate(order):
        vals = [scores.loc[(scores["method"] == m)
                           & (scores["size_change"] == c),
                           "site_sc_rmsd"].median() for c in cats2]
        ax.bar(np.arange(len(cats2)) + i * width, vals, width=width,
               label=m, color=PALETTE[i % len(PALETTE)], alpha=0.85,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(np.arange(len(cats2)) + 0.4 - width / 2,
                  [labels[c] for c in cats2], fontsize=8)
    ax.set_ylabel("median side-chain RMSD (A)")
    ax.set_title("b  By volume change of the substitution", loc="left",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig5_stratified")
    plt.close(fig)


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset_pairs.tsv")
    ap.add_argument("--scores", default="per_pair_scores.tsv")
    args = ap.parse_args()

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(DATA / args.dataset, sep="\t")
    ds_summary, full = dataset_analysis(full)
    fig_dataset(full)
    fig_substitution_matrix(full)
    print("[s10] dataset summary:", json.dumps(ds_summary, indent=2,
                                               default=str))

    out: dict = {"dataset": ds_summary}
    score_path = RESULTS / args.scores
    if score_path.exists():
        scores = pd.read_csv(score_path, sep="\t")
        bm_summary, scores, _wide = benchmark_analysis(scores)
        table = pd.read_csv(TABLES / "benchmark_per_method.csv")
        fig_benchmark(scores, table)
        fig_stratified(scores)
        fig_partial_subsets(scores)
        out["benchmark"] = bm_summary
        print("[s10] benchmark summary:", json.dumps(bm_summary, indent=2,
                                                     default=str))
    else:
        print(f"[s10] no scores at {score_path}; dataset analysis only")

    (RESULTS / "summary.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"[s10] tables -> {TABLES}")
    print(f"[s10] figures -> {FIGS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
