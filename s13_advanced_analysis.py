"""
Stage 13 -- studies that need the replicate control.

Stage 12 measured how far apart two independent crystal structures of the
*same* protein are.  That turns several loose statements in the benchmark into
testable ones:

  Study 1  Reproducibility floor.  How much do two determinations of the same
           protein disagree, by the same metrics used to score methods?
  Study 2  Mutation signal.  Can each metric tell a mutation pair from a
           replicate pair at all?  Reported as the probability that a randomly
           chosen mutation pair differs more than a randomly chosen replicate
           pair (an AUC).  0.5 means the metric carries no mutation signal.
           Pairs are matched on chain length and resolution first, so the
           answer is not an artefact of mutation pairs being bigger or worse
           resolved.
  Study 3  Crystallographic confounders.  How much of the wild-type/mutant
           difference survives restricting to pairs with matched ligands and
           high coverage?
  Study 4  Backbone response.  How often does a point mutation move the
           backbone further than two determinations of the same protein do?
  Study 5  Methods against the floor.  Is any method's side-chain error within
           the range two experiments disagree by?
  Study 6  Scoring-function ablations.  Paired comparisons in which exactly one
           term of the scoring function is added: a rotamer prior conditioned
           on the backbone conformation of the site, or an atom-level
           solvation term.  Everything else is held fixed, so the paired
           difference is the value of that term alone.
  Study 7  Error decomposition.  Each method's side-chain error split by
           whether chi1 landed in the right rotamer well, with the replicate
           sites split the same way.  Separates rotamer *selection* error from
           the limits of a discrete template representation.
  Study 8  Backbone motion.  For the methods that can move the backbone, how
           far they moved it, how far the experiment moved it, and whether the
           motion brought the structure closer to the mutant than doing
           nothing would have.

Every comparison is made with the metric implementations used to score the
benchmark, so the floor and the scores are on the same scale.
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from scipy import stats                                          # noqa: E402
from scipy.spatial import cKDTree                                 # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval import metrics as M                                    # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STRUCT = DATA / "structures"
PRED = ROOT / "results" / "predictions"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"
REPORT_FIGS = ROOT / "report" / "figures"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
PALETTE = ["#4C6EF5", "#F76707", "#2F9E44", "#AE3EC9", "#F08C00",
           "#1098AD", "#E03131", "#5C940D"]


def save_fig(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    if REPORT_FIGS.exists():
        fig.savefig(REPORT_FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
N_BOOT = 2000
RNG = np.random.default_rng(20260207)


def boot_ci(x, stat=np.median, n=N_BOOT, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(stat(x))
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    draws = stat(x[idx], axis=1)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def fmt(p, lo, hi, nd=3):
    return {"value": round(p, nd), "ci_lo": round(lo, nd), "ci_hi": round(hi, nd)}


def auc_and_p(a, b):
    """P(a > b) for independent samples, with a Mann-Whitney p-value."""
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if len(a) < 10 or len(b) < 10:
        return float("nan"), float("nan"), len(a), len(b)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(u / (len(a) * len(b))), float(p), len(a), len(b)


def match_pairs(mut: pd.DataFrame, rep: pd.DataFrame) -> pd.DataFrame:
    """1:1 nearest-neighbour match of mutation pairs to replicate pairs.

    Matching is on log chain length and worst resolution, because a replicate
    set that happened to be shorter or better resolved would make mutation
    pairs look more different for reasons that have nothing to do with the
    mutation.  Matching is without replacement so no replicate is reused.
    """
    cols = ["log_len", "worst_resolution"]
    m = mut.dropna(subset=cols).copy()
    r = rep.dropna(subset=cols).copy()
    if m.empty or r.empty:
        return pd.DataFrame()
    scale = np.array([r[c].std() or 1.0 for c in cols])
    tree = cKDTree(r[cols].to_numpy() / scale)
    used, keep_m, keep_r = set(), [], []
    # query several neighbours so that "without replacement" rarely fails
    dist, idx = tree.query(m[cols].to_numpy() / scale, k=min(12, len(r)))
    idx = np.atleast_2d(idx)
    for row_i, cands in enumerate(idx):
        for j in np.atleast_1d(cands):
            if j not in used:
                used.add(int(j))
                keep_m.append(m.index[row_i])
                keep_r.append(r.index[int(j)])
                break
    return pd.DataFrame({"mut_idx": keep_m, "rep_idx": keep_r})


# --------------------------------------------------------------------------- #
# backbone motion: how far a method moved the backbone, and whether it helped
# --------------------------------------------------------------------------- #

MOTION_METHODS = ("md_min", "md_relax")
LOCAL_RADIUS = 8.0


def _ca_rmsd(a: "M.Chain", b: "M.Chain", exclude: int) -> float:
    """Optimally superimposed CA RMSD over residues shared by a and b."""
    shared = [i for i in sorted(set(a.resnums) & set(b.resnums))
              if i != exclude and a.resname(i) == b.resname(i)]
    pairs = [(a.atom(i, "CA"), b.atom(i, "CA")) for i in shared]
    pairs = [(p, q) for p, q in pairs if p is not None and q is not None]
    if len(pairs) < 10:
        return float("nan")
    x = np.array([p for p, _ in pairs])
    y = np.array([q for _, q in pairs])
    rot, trans = M.kabsch(x, y)
    return float(M.rmsd(M.apply_transform(x, rot, trans), y))


def _local_bb_rmsd(a: "M.Chain", b: "M.Chain", site: int) -> float:
    """Backbone RMSD of the 8 A shell, in the frame of the global CA fit."""
    shared = [i for i in sorted(set(a.resnums) & set(b.resnums))
              if i != site and a.resname(i) == b.resname(i)]
    pairs = [(a.atom(i, "CA"), b.atom(i, "CA")) for i in shared]
    pairs = [(p, q) for p, q in pairs if p is not None and q is not None]
    if len(pairs) < 10:
        return float("nan")
    rot, trans = M.kabsch(np.array([p for p, _ in pairs]),
                          np.array([q for _, q in pairs]))
    shell = [i for i in M.neighbours_within(b, site, LOCAL_RADIUS)
             if i != site and i in a.residues
             and a.resname(i) == b.resname(i)]
    u, v = [], []
    for i in shell:
        for name in M.BACKBONE:
            p, q = a.atom(i, name), b.atom(i, name)
            if p is not None and q is not None:
                u.append(M.apply_transform(p[None, :], rot, trans)[0])
                v.append(q)
    if len(u) < 4:
        return float("nan")
    return float(M.rmsd(np.array(u), np.array(v)))


def backbone_motion(pairs_tsv: pathlib.Path) -> pd.DataFrame | None:
    """Measure, per prediction, how far the backbone moved and whether it helped.

    Only methods that can move the backbone are measured; for the grafting
    baselines the motion is zero by construction and measuring it would only
    report floating-point noise.
    """
    if not pairs_tsv.exists() or not PRED.exists():
        return None
    df = pd.read_csv(pairs_tsv, sep="\t")
    rows = []
    for m_ in MOTION_METHODS:
        d = PRED / m_
        if not d.is_dir():
            continue
        have = {p.name.split(".pdb")[0] for p in d.glob("*.pdb*")}
        sub = df[df["pair_id"].isin(have)]
        print(f"[s13] backbone motion: {m_}, {len(sub)} predictions")
        for r in sub.itertuples():
            site = int(r.seq_index) + 1
            try:
                wt = M.read_chain(STRUCT / f"{r.wt_entry}_{r.wt_chain}.pdb.gz")
                mut = M.read_chain(STRUCT / f"{r.mut_entry}_{r.mut_chain}.pdb.gz")
                pred = M.read_chain(next(d.glob(f"{r.pair_id}.pdb*")))
            except Exception:                                    # noqa: BLE001
                continue
            rows.append({
                "pair_id": r.pair_id, "method": m_,
                "motion_ca_rmsd": _ca_rmsd(pred, wt, site),
                "motion_local_bb_rmsd": _local_bb_rmsd(pred, wt, site),
                "target_ca_rmsd": _ca_rmsd(mut, wt, site),
                "err_ca_rmsd": _ca_rmsd(pred, mut, site),
            })
    return pd.DataFrame(rows) if rows else None


# --------------------------------------------------------------------------- #
# figures for the studies that need the replicate control
# --------------------------------------------------------------------------- #

def fig_backbone_motion(mo: pd.DataFrame, recs: list[dict],
                        rep_median: float | None) -> None:
    """Did the backbone motion go the right way, and was it the right size?"""
    methods = [r["method"] for r in recs]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

    ax = axes[0]
    for i, m_ in enumerate(methods):
        s_ = mo[mo["method"] == m_]
        ax.scatter(s_["target_ca_rmsd"], s_["motion_ca_rmsd"], s=14,
                   alpha=0.65, color=PALETTE[i % len(PALETTE)], label=m_,
                   edgecolors="none")
    lim = np.nanpercentile(
        pd.concat([mo["target_ca_rmsd"], mo["motion_ca_rmsd"]]), 99)
    lim = float(lim) if np.isfinite(lim) else 1.0
    ax.plot([0, lim], [0, lim], color="black", lw=0.8, ls="--",
            label="motion = experimental change")
    if rep_median:
        ax.axhline(rep_median, color=PALETTE[6], lw=0.9, ls=":",
                   label=f"replicate median ({rep_median:.2f} A)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("experimental change, wild type to mutant (A)")
    ax.set_ylabel("motion produced by the protocol (A)")
    ax.set_title("(a) size and correlation of the motion", fontsize=9)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    width = 0.38
    xs = np.arange(len(methods))
    tgt = [r["target"]["value"] for r in recs]
    err = [r["error_after_motion"]["value"] for r in recs]
    ax.bar(xs - width / 2, tgt, width, color=PALETTE[0],
           label="wild type vs mutant (do nothing)")
    ax.bar(xs + width / 2, err, width, color=PALETTE[1],
           label="prediction vs mutant")
    for x, (t, e) in enumerate(zip(tgt, err)):
        ax.text(x - width / 2, t, f"{t:.3f}", ha="center", va="bottom",
                fontsize=7)
        ax.text(x + width / 2, e, f"{e:.3f}", ha="center", va="bottom",
                fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels(methods, fontsize=8)
    ax.set_ylabel("median CA RMSD (A)")
    ax.set_title("(b) did the motion reduce the error?", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig9_backbone_motion")



def fig_scoring_ablations(comps: list[dict]) -> None:
    """Paired ablation: unconditional prior vs backbone-conditioned prior."""
    n = len(comps)
    fig, axes = plt.subplots(1, n + 1, figsize=(3.1 * (n + 1), 3.2))
    axes = np.atleast_1d(axes)

    for ax, rec in zip(axes, comps):
        labels = ["unconditional", "backbone-\nconditioned"]
        vals = [rec["baseline_median"], rec["conditioned_median"]]
        ax.bar(labels, vals, color=[PALETTE[0], PALETTE[2]], width=0.55)
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("median side-chain RMSD (A)")
        ax.set_title(f"{rec['baseline']} -> {rec['conditioned']}\n"
                     f"n = {rec['n_pairs']}, p = {rec['wilcoxon_p']:.2g}",
                     fontsize=8)
        ax.set_ylim(0, max(vals) * 1.25)

    ax = axes[-1]
    width = 0.8 / max(n, 1)
    states = ["H", "E", "C"]
    for i, rec in enumerate(comps):
        by = rec.get("by_secondary_structure", {})
        xs, ys = [], []
        for j, s_ in enumerate(states):
            if s_ not in by:
                continue
            xs.append(j + (i - (n - 1) / 2) * width)
            ys.append(by[s_]["conditioned_median"] - by[s_]["baseline_median"])
        if xs:
            ax.bar(xs, ys, width=width * 0.9, color=PALETTE[i % len(PALETTE)],
                   label=rec["conditioned"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(["helix", "sheet", "coil"])
    ax.set_ylabel("change in median RMSD (A)")
    ax.set_title("benefit by backbone state\n(negative is better)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig7_scoring_ablations")


def fig_error_decomposition(rows: list[dict], floor: dict) -> None:
    """Side-chain error split by whether the rotamer well was chosen right."""
    rows = sorted(rows, key=lambda r: r["rmsd_when_chi1_correct"])
    names = [r["method"] for r in rows]
    y = np.arange(len(rows))
    hit = [r["rmsd_when_chi1_correct"] for r in rows]
    miss = [r["rmsd_when_chi1_wrong"] for r in rows]
    hit_err = [[h - r["ci_lo_correct"] for h, r in zip(hit, rows)],
               [r["ci_hi_correct"] - h for h, r in zip(hit, rows)]]
    miss_err = [[m - r["ci_lo_wrong"] for m, r in zip(miss, rows)],
                [r["ci_hi_wrong"] - m for m, r in zip(miss, rows)]]

    has_dec = all("term_well_selection" in r for r in rows)
    fig, axs = plt.subplots(1, 2 if has_dec else 1,
                            figsize=(9.6 if has_dec else 6.6,
                                     0.42 * len(rows) + 2.0))
    axs = np.atleast_1d(axs)
    ax = axs[0]
    ax.barh(y + 0.19, hit, height=0.36, xerr=hit_err, color=PALETTE[2],
            error_kw={"lw": 0.8}, label="chi1 within 40 deg")
    ax.barh(y - 0.19, miss, height=0.36, xerr=miss_err, color=PALETTE[6],
            error_kw={"lw": 0.8}, label="chi1 outside 40 deg")
    f = floor.get("floor_when_chi1_agrees", {}).get("value")
    if f:
        ax.axvline(f, color="black", linestyle="--", linewidth=1.0,
                   label=f"experimental floor ({f:.3f} A)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("mutated side-chain RMSD (A), median with bootstrap 95% CI")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("(a) error by rotamer-well outcome", fontsize=9)

    if has_dec:
        ax2 = axs[1]
        terms = [("term_well_selection", "wrong rotamer well", PALETTE[6]),
                 ("term_within_well", "wrong template within the well",
                  PALETTE[4]),
                 ("term_representation", "template library limit", PALETTE[5])]
        left = np.zeros(len(rows))
        for key, lab, col in terms:
            w = np.array([max(r[key], 0.0) for r in rows])
            ax2.barh(y, w, left=left, height=0.6, color=col, label=lab)
            left += w
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.set_xlabel("mean RMSD above the experimental floor (A)")
        ax2.set_title("(b) additive decomposition of the gap", fontsize=9)
        ax2.legend(fontsize=7, frameon=False, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig8_error_decomposition")


# --------------------------------------------------------------------------- #
def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    rep_path = RESULTS / "replicate_pairs.tsv"
    site_path = RESULTS / "replicate_sites.tsv"
    if not rep_path.exists():
        print("[s13] no replicate control yet; run s12 first")
        return 1

    rep = pd.read_csv(rep_path, sep="\t")
    sites = pd.read_csv(site_path, sep="\t") if site_path.exists() \
        else pd.DataFrame()
    mut = pd.read_csv(DATA / "dataset_pairs.tsv", sep="\t")
    mut["worst_resolution"] = mut[["wt_resolution", "mut_resolution"]].max(axis=1)
    mut["log_len"] = np.log(mut["seq_len"].clip(lower=1))
    rep["log_len"] = np.log(rep["seq_len"].clip(lower=1))

    # ---------------------------------------------------- Study 1: the floor
    METRICS = [("ca_rmsd", "ca_rmsd", "global CA RMSD (A)"),
               ("tm_score", "tm_score", "TM-score"),
               ("lddt_pair", "lddt_pair", "all-atom lDDT")]
    study1 = {"n_replicate_pairs": int(len(rep)),
              "n_mutation_pairs": int(len(mut))}
    for key, rcol, label in METRICS:
        study1[key] = {
            "label": label,
            "replicate": fmt(*boot_ci(rep[rcol])),
            "mutation": fmt(*boot_ci(mut[key])),
        }
    if not sites.empty:
        study1["replicate_sidechain_rmsd"] = fmt(*boot_ci(sites["sc_rmsd"]))
        study1["replicate_chi1_agreement_within_40deg"] = fmt(
            *boot_ci(sites.loc[sites.chi1_agree >= 0, "chi1_agree"],
                     stat=np.mean))
        study1["n_replicate_sites"] = int(len(sites))
    out["study1_reproducibility_floor"] = study1

    # ------------------------------------------- Study 2: is there a signal?
    pairs = match_pairs(mut, rep)
    study2 = {"n_matched": int(len(pairs)),
              "matching": "1:1 nearest neighbour on log chain length and "
                          "worst resolution, without replacement"}
    if len(pairs) >= 50:
        m = mut.loc[pairs["mut_idx"]]
        r = rep.loc[pairs["rep_idx"]]
        study2["balance"] = {
            "median_len_mutation": float(np.median(m["seq_len"])),
            "median_len_replicate": float(np.median(r["seq_len"])),
            "median_res_mutation": float(np.median(m["worst_resolution"])),
            "median_res_replicate": float(np.median(r["worst_resolution"])),
        }
        rows = []
        for key, rcol, label in METRICS:
            a, p, na, nb = auc_and_p(m[key], r[rcol])
            rows.append({"metric": key, "label": label, "auc": round(a, 4),
                         "p": p, "n_mutation": na, "n_replicate": nb,
                         "interpretation":
                             "no mutation signal" if abs(a - 0.5) < 0.05
                             else "distinguishable"})
        # local backbone, the metric closest to the mutation
        if "local_bb_rmsd_global_frame" in mut:
            rows.append({"metric": "local_bb_rmsd_global_frame",
                         "label": "local backbone RMSD (8 A shell)",
                         "auc": float("nan"), "p": float("nan"),
                         "n_mutation": int(m["local_bb_rmsd_global_frame"]
                                           .notna().sum()),
                         "n_replicate": 0,
                         "interpretation": "no replicate counterpart"})
        pd.DataFrame(rows).to_csv(TABLES / "study2_signal.csv", index=False)
        study2["metrics"] = rows
    out["study2_mutation_signal"] = study2

    # ------------------------------------- Study 3: crystallographic context
    study3 = {}
    for flag, name in [("strict", "strict (matched ligands, >=95% coverage)"),
                       ("ligand_match", "matched ligand composition")]:
        if flag not in mut:
            continue
        yes = mut[mut[flag] == 1]
        no = mut[mut[flag] == 0]
        study3[flag] = {
            "definition": name,
            "n_yes": int(len(yes)), "n_no": int(len(no)),
            "ca_rmsd_yes": fmt(*boot_ci(yes["ca_rmsd"])),
            "ca_rmsd_no": fmt(*boot_ci(no["ca_rmsd"])),
            "local_bb_yes": fmt(*boot_ci(yes["local_bb_rmsd_global_frame"])),
            "local_bb_no": fmt(*boot_ci(no["local_bb_rmsd_global_frame"])),
        }
    # resolution dependence: coordinate error inflates apparent difference
    bins = [(0, 1.5), (1.5, 1.8), (1.8, 2.1), (2.1, 2.5)]
    res_rows = []
    for lo, hi in bins:
        sel = mut[(mut.worst_resolution > lo) & (mut.worst_resolution <= hi)]
        selr = rep[(rep.worst_resolution > lo) & (rep.worst_resolution <= hi)]
        if len(sel) < 20:
            continue
        p, l, h = boot_ci(sel["ca_rmsd"])
        pr, lr, hr = boot_ci(selr["ca_rmsd"]) if len(selr) >= 20 else (
            float("nan"),) * 3
        res_rows.append({"resolution_bin": f"{lo}-{hi}", "n_mutation": len(sel),
                         "mutation_ca_rmsd": round(p, 4),
                         "mutation_ci_lo": round(l, 4),
                         "mutation_ci_hi": round(h, 4),
                         "n_replicate": len(selr),
                         "replicate_ca_rmsd": round(pr, 4) if pr == pr else None})
    pd.DataFrame(res_rows).to_csv(TABLES / "study3_resolution.csv", index=False)
    study3["by_resolution"] = res_rows
    out["study3_crystallographic_context"] = study3

    # -------------------------------------------- Study 4: backbone response
    if len(rep) >= 50:
        floor = float(np.nanpercentile(rep["ca_rmsd"], 95))
        moved = float((mut["ca_rmsd"] > floor).mean())
        out["study4_backbone_response"] = {
            "replicate_ca_rmsd_p95": round(floor, 4),
            "definition": "a mutation pair is counted as having moved if its "
                          "global CA RMSD exceeds the 95th percentile of "
                          "replicate pairs, i.e. further than 95% of "
                          "same-protein redeterminations",
            "fraction_of_mutation_pairs_above_floor": round(moved, 4),
            "n_mutation_pairs": int(len(mut)),
        }

    # ------------------------------------------ Study 5: methods vs the floor
    sc_path = RESULTS / "per_pair_scores.tsv"
    if sc_path.exists() and not sites.empty:
        scores = pd.read_csv(sc_path, sep="\t")
        scores = scores[scores["status"] == "ok"]

        # Restrict to the matched subset, exactly as the benchmark does.  Taking
        # each method's median over whatever pairs it happens to define
        # site_sc_rmsd on would compare methods on different subsets, which is
        # the error the matched subset exists to prevent.
        n_pairs_tot = max(scores["pair_id"].nunique(), 1)
        full = [m for m in sorted(scores["method"].unique())
                if scores.loc[scores["method"] == m, "pair_id"].nunique()
                / n_pairs_tot >= 0.90]
        pred = [m for m in full if m != "null_wt"]
        comp = scores.pivot_table(index="pair_id", columns="method",
                                  values="site_sc_complete", aggfunc="first")
        cols = [m for m in pred if m in comp]
        nontrivial = set(scores.loc[~scores["mut_aa"].isin(["G", "A"]),
                                    "pair_id"])
        keep = {p for p in comp.index[(comp[cols] == 1).all(axis=1)]
                if p in nontrivial}
        scores = scores[scores["pair_id"].isin(keep)]

        floor_p, floor_lo, floor_hi = boot_ci(sites["sc_rmsd"])
        rows = []
        for m_ in sorted(scores["method"].unique()):
            v = scores.loc[scores["method"] == m_, "site_sc_rmsd"]
            p, lo, hi = boot_ci(v)
            if not np.isfinite(p):
                continue
            a, pv, na, nb = auc_and_p(v, sites["sc_rmsd"])
            rows.append({
                "method": m_, "n": int(v.notna().sum()),
                "site_sc_rmsd_median": round(p, 4),
                "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                "ratio_to_floor": round(p / floor_p, 3) if floor_p else None,
                "auc_vs_floor": round(a, 4) if a == a else None,
                "p_vs_floor": pv,
                "at_or_below_floor": bool(p <= floor_hi),
            })
        pd.DataFrame(rows).to_csv(TABLES / "study5_methods_vs_floor.csv",
                                  index=False)
        out["study5_methods_vs_floor"] = {
            "replicate_sidechain_floor": fmt(floor_p, floor_lo, floor_hi),
            "n_replicate_sites": int(len(sites)),
            "n_matched_pairs": int(len(keep)),
            "subset": "matched subset: pairs where every fully evaluated "
                      "predictive method built a complete side chain, "
                      "excluding Gly/Ala targets",
            "floor_caveat": "the floor is measured between two determinations "
                            "of the SAME residue, so it is the accuracy limit "
                            "imposed by experimental reproducibility, not a "
                            "score any method should be expected to reach",
            "methods": rows,
        }

    # ------------------------------ Study 6: does backbone conditioning help?
    #
    # graft_bbdep differs from graft_modal, and rotamer_scan_bb from
    # rotamer_scan, in exactly one respect: the rotamer prior is conditioned on
    # the three-state backbone conformation of the site.  Templates, grafting
    # geometry, clash function and everything else are shared, so a paired
    # comparison on the same pairs isolates the value of backbone-dependent
    # rotamer statistics -- the single most widely used piece of prior
    # knowledge in side-chain modelling.
    if sc_path.exists() and not sites.empty:
        def by_method(col):
            return scores.pivot_table(index="pair_id", columns="method",
                                      values=col, aggfunc="first")

        def by_method_str(col):
            return (scores.drop_duplicates(["pair_id", "method"])
                    .pivot(index="pair_id", columns="method", values=col))

        sc_piv = by_method("site_sc_rmsd")
        c1_piv = by_method("chi1_correct")
        ss_piv = by_method_str("ss_wt_site")
        study6 = {"ablation": "each pair differs in exactly one term of the "
                              "scoring function: a backbone-conditioned "
                              "rotamer prior, or an atom-level solvation "
                              "term; everything else is identical",
                  "subset": "matched subset, Gly/Ala targets excluded",
                  "comparisons": []}
        for base, cond in [("graft_modal", "graft_bbdep"),
                           ("rotamer_scan", "rotamer_scan_bb"),
                           ("rotamer_scan", "rotamer_scan_solv")]:
            if base not in sc_piv or cond not in sc_piv:
                continue
            a, b = sc_piv[base], sc_piv[cond]
            ok = a.notna() & b.notna()
            a, b = a[ok], b[ok]
            if len(a) < 50:
                continue
            d = (b - a).to_numpy()
            try:
                _w, pw = stats.wilcoxon(a, b, zero_method="zsplit")
            except Exception:                                   # noqa: BLE001
                pw = float("nan")
            rec = {
                "baseline": base, "conditioned": cond, "n_pairs": int(len(a)),
                "baseline_median": round(float(np.median(a)), 4),
                "conditioned_median": round(float(np.median(b)), 4),
                # the median of the paired differences is uninformative when
                # most pairs are unchanged, so the mean difference and the
                # Hodges-Lehmann estimate (median of pairwise averages,
                # the location estimate the signed-rank test implies) are
                # reported alongside it
                "median_change": round(float(np.median(d)), 4),
                "mean_change": round(float(np.mean(d)), 4),
                "shift_estimate": round(float(np.median(
                    (d[:, None] + d[None, :]).ravel() / 2.0)), 4)
                if len(d) <= 1200 else None,
                "median_shift": round(float(np.median(b) - np.median(a)), 4),
                "fraction_improved": round(float((d < -1e-6).mean()), 4),
                "fraction_worsened": round(float((d > 1e-6).mean()), 4),
                "fraction_identical": round(float((np.abs(d) <= 1e-6).mean()), 4),
                "wilcoxon_p": pw,
            }
            c1a = c1_piv[base][ok] if base in c1_piv else pd.Series(dtype=float)
            c1b = c1_piv[cond][ok] if cond in c1_piv else pd.Series(dtype=float)
            if c1a.notna().any() and c1b.notna().any():
                rec["baseline_chi1_within_40deg"] = round(float(c1a.mean()), 4)
                rec["conditioned_chi1_within_40deg"] = round(float(c1b.mean()), 4)
            # stratify by the backbone state the prior conditions on: if the
            # conditioning carries information it should matter most in helix
            # and sheet, where rotamer preferences are strongest
            ssv = (ss_piv[base][ok] if base in ss_piv
                   else pd.Series(index=a.index, dtype=object))
            by_ss = {}
            for s_ in ("H", "E", "C"):
                sel = ssv == s_
                if int(sel.sum()) < 30:
                    continue
                by_ss[s_] = {
                    "n": int(sel.sum()),
                    "baseline_median": round(float(np.median(a[sel])), 4),
                    "conditioned_median": round(float(np.median(b[sel])), 4)}
            if by_ss:
                rec["by_secondary_structure"] = by_ss
            study6["comparisons"].append(rec)
        if study6["comparisons"]:
            pd.json_normalize(study6["comparisons"]).to_csv(
                TABLES / "study6_backbone_conditioning.csv", index=False)
            out["study6_backbone_conditioning"] = study6
            fig_scoring_ablations(study6["comparisons"])

    # --------------------- Study 7: is the error selection or representation?
    #
    # A grafted side chain can be wrong in two different ways: the right
    # rotamer well was chosen but the fine geometry is imperfect, or the wrong
    # well was chosen altogether.  Splitting each method's error by whether
    # chi1 landed within the conventional 40 degree tolerance separates them,
    # and the replicate sites give the same split for two experiments.  If the
    # within-tolerance stratum sits near the experimental floor while the
    # out-of-tolerance stratum does not, then the entire deficit is rotamer
    # *selection* and a better library would not help.
    #
    # The strata also support an additive decomposition of each method's mean
    # error into three terms that sum to the whole gap above the experimental
    # floor:
    #   well selection  how much is lost by choosing the wrong rotamer well as
    #                   often as the method does rather than as often as the
    #                   oracle does, holding the within-stratum errors fixed;
    #   within well     how much is lost by choosing badly *inside* the right
    #                   well, i.e. the oracle's advantage at equal hit rate;
    #   representation  what remains at the oracle, the limit of a discrete
    #                   1,575-template library on a fixed backbone.
    # Means are used rather than medians because only means are additive.
    if sc_path.exists() and not sites.empty:
        hit_rows = []
        for m_ in sorted(scores["method"].unique()):
            s_ = scores[scores["method"] == m_]
            if "chi1_correct" not in s_ or s_["chi1_correct"].notna().sum() < 30:
                continue
            hit = s_[s_["chi1_correct"] == 1]["site_sc_rmsd"].dropna()
            miss = s_[s_["chi1_correct"] == 0]["site_sc_rmsd"].dropna()
            if len(hit) < 20 or len(miss) < 20:
                continue
            hp, hlo, hhi = boot_ci(hit)
            mp, mlo, mhi = boot_ci(miss)
            hit_rows.append({
                "method": m_,
                "n_chi1_within_40deg": int(len(hit)),
                "n_chi1_outside": int(len(miss)),
                "rmsd_when_chi1_correct": round(hp, 4),
                "ci_lo_correct": round(hlo, 4), "ci_hi_correct": round(hhi, 4),
                "rmsd_when_chi1_wrong": round(mp, 4),
                "ci_lo_wrong": round(mlo, 4), "ci_hi_wrong": round(mhi, 4),
                "penalty_for_wrong_well": round(mp - hp, 4),
                "hit_rate": round(len(hit) / (len(hit) + len(miss)), 4),
                "mean_correct": round(float(hit.mean()), 4),
                "mean_wrong": round(float(miss.mean()), 4),
            })
        # three-term additive decomposition against the oracle and the floor
        orc = next((r for r in hit_rows if r["method"] == "oracle_rotamer"),
                   None)
        floor_tot = float(np.mean(sites["sc_rmsd"].dropna())) \
            if not sites.empty else float("nan")
        if orc is not None and np.isfinite(floor_tot):
            po, ho, mo = orc["hit_rate"], orc["mean_correct"], orc["mean_wrong"]
            e_oracle = po * ho + (1 - po) * mo
            for r in hit_rows:
                p, hm, mm = r["hit_rate"], r["mean_correct"], r["mean_wrong"]
                e_obs = p * hm + (1 - p) * mm
                e_fixed_sel = po * hm + (1 - po) * mm   # oracle's hit rate
                r["mean_rmsd"] = round(e_obs, 4)
                r["gap_above_floor"] = round(e_obs - floor_tot, 4)
                r["term_well_selection"] = round(e_obs - e_fixed_sel, 4)
                r["term_within_well"] = round(e_fixed_sel - e_oracle, 4)
                r["term_representation"] = round(e_oracle - floor_tot, 4)
                tot = e_obs - floor_tot
                if tot > 1e-9:
                    r["share_well_selection"] = round(
                        (e_obs - e_fixed_sel) / tot, 4)
                    r["share_within_well"] = round(
                        (e_fixed_sel - e_oracle) / tot, 4)
                    r["share_representation"] = round(
                        (e_oracle - floor_tot) / tot, 4)
        if hit_rows:
            rep_hit = sites.loc[sites.chi1_agree == 1, "sc_rmsd"].dropna()
            rep_miss = sites.loc[sites.chi1_agree == 0, "sc_rmsd"].dropna()
            fl = {"n_sites_chi1_agree": int(len(rep_hit)),
                  "n_sites_chi1_disagree": int(len(rep_miss))}
            if len(rep_hit) >= 20:
                fl["floor_when_chi1_agrees"] = fmt(*boot_ci(rep_hit))
            if len(rep_miss) >= 20:
                fl["floor_when_chi1_disagrees"] = fmt(*boot_ci(rep_miss))
            pd.DataFrame(hit_rows).to_csv(
                TABLES / "study7_error_decomposition.csv", index=False)
            fig_error_decomposition(hit_rows, fl)
            out["study7_error_decomposition"] = {
                "definition": "each method's mutated side-chain RMSD split by "
                              "whether its chi1 fell within 40 degrees of the "
                              "experimental mutant; the replicate sites are "
                              "split the same way",
                "subset": "matched subset, Gly/Ala targets excluded",
                "decomposition": "mean error above the experimental floor "
                                 "split into well selection, choice within the "
                                 "well, and the residual limit of the "
                                 "template representation; the three terms "
                                 "sum to the gap",
                "experimental_floor_mean": round(floor_tot, 4)
                if np.isfinite(floor_tot) else None,
                "methods": hit_rows,
                "experimental_floor": fl,
            }

    # ----------------------- Study 8: does the backbone motion go anywhere?
    #
    # Every discrete method holds the backbone fixed, so for them this question
    # is vacuous.  The molecular-dynamics protocols do move it, which makes
    # three separate things measurable and worth separating:
    #   how far   the motion the protocol produced, prediction vs wild type;
    #   how far it should have gone, experiment vs wild type;
    #   whether it helped, prediction-vs-mutant against wild-type-vs-mutant,
    #             paired on the same pairs.
    # A protocol can move the backbone a realistic distance in a useless
    # direction, and only the third quantity distinguishes that from success.
    if sc_path.exists():
        mo = backbone_motion(DATA / "benchmark_test.tsv")
        if mo is not None and not mo.empty:
            mo.to_csv(RESULTS / "backbone_motion.tsv", sep="\t", index=False)
            study8 = {"definition":
                      "motion = CA RMSD between the prediction and the "
                      "wild-type input; target = CA RMSD between the "
                      "experimental mutant and the wild type; a prediction "
                      "helped if it is closer to the mutant than the wild "
                      "type is",
                      "methods": []}
            fl_rep = float(np.nanmedian(rep["ca_rmsd"])) if len(rep) else None
            for m_ in sorted(mo["method"].unique()):
                s_ = mo[mo["method"] == m_]
                if len(s_) < 10:
                    continue
                move = s_["motion_ca_rmsd"].dropna()
                tgt = s_["target_ca_rmsd"].dropna()
                err = s_["err_ca_rmsd"].dropna()
                both = s_.dropna(subset=["err_ca_rmsd", "target_ca_rmsd"])
                try:
                    _w, pw = stats.wilcoxon(both["err_ca_rmsd"],
                                            both["target_ca_rmsd"],
                                            zero_method="zsplit")
                except Exception:                                # noqa: BLE001
                    pw = float("nan")
                rec = {
                    "method": m_, "n_pairs": int(len(s_)),
                    "motion": fmt(*boot_ci(move)),
                    "target": fmt(*boot_ci(tgt)),
                    "error_after_motion": fmt(*boot_ci(err)),
                    "local_motion": fmt(*boot_ci(s_["motion_local_bb_rmsd"])),
                    "fraction_closer_than_wild_type":
                        round(float((both["err_ca_rmsd"]
                                     < both["target_ca_rmsd"]).mean()), 4),
                    "wilcoxon_p_vs_wild_type": pw,
                }
                if fl_rep:
                    rec["motion_over_replicate_median"] = round(
                        float(np.median(move)) / fl_rep, 3)
                study8["methods"].append(rec)
            if study8["methods"]:
                study8["replicate_ca_rmsd_median"] = fl_rep
                pd.json_normalize(study8["methods"]).to_csv(
                    TABLES / "study8_backbone_motion.csv", index=False)
                fig_backbone_motion(mo, study8["methods"], fl_rep)
                out["study8_backbone_motion"] = study8

    (RESULTS / "advanced_studies.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str)[:4000])
    print(f"\n[s13] -> {RESULTS / 'advanced_studies.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

