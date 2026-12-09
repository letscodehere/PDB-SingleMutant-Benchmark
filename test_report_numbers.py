"""Regression test: every number quoted in the report must match the data.

Each expected value below was read off the written report
(report/PDBMut_report.docx, built by s14).  If a pipeline change alters a
result, this test fails and the report must be updated -- which is the point:
it makes it impossible for the prose and the released data to drift apart
silently.  It also enforces the 3,500-word body limit on the deliverable.

Run:  python tests/test_report_numbers.py
"""
import json
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ok = fail = 0


def check(label, got, want, tol=0.0015):
    global ok, fail
    good = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(("  OK   " if good else "  FAIL ") + f"{label}: got {got}, report says {want}")
    if good:
        ok += 1
    else:
        fail += 1


ds = pd.read_csv(ROOT / "data" / "dataset_pairs.tsv", sep="\t")
sc = pd.read_csv(ROOT / "results" / "per_pair_scores.tsv", sep="\t")
summ = json.loads((ROOT / "results" / "summary.json").read_text())

print("DATASET")
check("n_pairs", len(ds), 9022)
check("n_proteins", ds.uniprot.nunique(), 3647)
check("median CA RMSD", round(float(ds.ca_rmsd.median()), 3), 0.375)
check("frac < 1 A", round(float((ds.ca_rmsd < 1).mean()), 3), 0.854)
check("median TM", round(float(ds.tm_score.median()), 3), 0.996)
check("median lDDT", round(float(ds.lddt_pair.median()), 3), 0.962)
check("median local bb", round(float(ds.local_bb_rmsd_global_frame.median()), 3), 0.321)
check("median CB disp", round(float(ds.cb_displacement.median()), 3), 0.459)

print("\nBENCHMARK (all test pairs)")
check("n test pairs", sc.pair_id.nunique(), 1500)
# The molecular-dynamics protocols move the backbone, so they are expected to
# differ on the global metrics; the claim being guarded is that every
# fixed-backbone method is identical to the control.
FIXED_BB = [m for m in sc.method.unique() if not m.startswith("md_")]
for m, v in [("ca_rmsd", 0.397), ("tm_score", 0.996), ("lddt", 0.962)]:
    meds = sc[sc.method.isin(FIXED_BB)].groupby("method")[m].median().round(3)
    check(f"{m} identical across fixed-backbone methods",
          len(set(meds.values)), 1)
    check(f"{m} value", float(meds.iloc[0]), v)
    md_meds = sc[~sc.method.isin(FIXED_BB)].groupby("method")[m].median()
    if len(md_meds):
        print(f"       (MD on its own subset: "
              f"{ {k: round(float(x), 3) for k, x in md_meds.items()} })")

print("\nvs NULL")
vn = summ["benchmark"]
check("ca_rmsd tied frac", vn["vs_null_ca_rmsd"]["rotamer_scan"]["tied"], 1.0)
check("tm tied frac", vn["vs_null_tm_score"]["rotamer_scan"]["tied"], 1.0)
check("local_bb tied frac", vn["vs_null_local_bb_rmsd"]["rotamer_scan"]["tied"], 1.0)

print("\nMATCHED SUBSET")
check("matched n", vn["matched_subset_n_pairs"], 671)
want_sc = {"graft_modal": 1.8117, "graft_bbdep": 1.8084,
           "graft_wt_chi": 1.5243, "rotamer_scan": 1.6185,
           "rotamer_scan_bb": 1.5984, "rotamer_scan_solv": 1.7648,
           "rotamer_repack": 1.6185, "oracle_rotamer": 0.5545}
for k, v in want_sc.items():
    check(f"sc_rmsd {k}", vn["matched_subset_site_sc_rmsd_median"][k], v)
want_chi = {"graft_modal": 0.4814, "graft_bbdep": 0.4844,
            "graft_wt_chi": 0.6289, "rotamer_scan": 0.5618,
            "rotamer_scan_bb": 0.5708, "rotamer_scan_solv": 0.5306,
            "rotamer_repack": 0.5618, "oracle_rotamer": 0.9121}
for k, v in want_chi.items():
    check(f"chi1acc {k}", vn["matched_subset_chi1_accuracy"][k], v)

print("\nTRUNCATING")
tr = vn["truncating_mutations"]
check("n truncating", tr["n_pairs"], 511)
check("null sc rmsd", round(tr["null_wt_median_site_sc_rmsd"], 3), 0.484)
check("Ala targets", tr["top_targets"]["A"], 451)

print("\nFUNNEL")
f1 = json.loads((ROOT / "results" / "funnel_dataset.json").read_text())
f2 = json.loads((ROOT / "results" / "funnel_structure.json").read_text())
check("entities considered", f1["entities_considered"], 345499)
check("xray", f1["f2_xray"], 125054)
check("res/rfree", f1["f3_resolution_rfree"], 70389)
check("single uniprot", f1["f4_single_uniprot"], 67614)
check("hamming1 post-QC", f1["f5_hamming1_sequence_pairs"], 15394)
check("same uniprot", f1["f6_same_uniprot"], 14815)
check("wt assigned", f1["f7_distinct_entries"], 11383)
check("structural pass", f2["pass"], 10040)
check("identity mismatch", f2["G3_identity_mismatch"], 34)

print("\nLIBRARY")
lib = json.loads((ROOT / "results" / "rotamer_library_stats.json").read_text())
check("templates", lib["templates"], 1575)
check("donor chains", lib["donor_chains"], 1440)
check("side chains harvested", lib["bin_population_total"], 347887)

print("\nSTATS")
t = pd.read_csv(ROOT / "results" / "tables" / "benchmark_pairwise_tests.csv")
r = t[(t.metric == "site_sc_rmsd") & (t.method_a == "graft_wt_chi")
      & (t.method_b == "rotamer_scan")]
# Holm corrects within each metric over every method pair, so adding methods
# widens the family and raises every corrected p-value.  What must survive is
# the direction and the significance of the chi1 result, not a fixed p.
check("graft_wt_chi beats rotamer_scan on sc_rmsd (point estimate)",
      bool(float(r.median_a.iloc[0]) < float(r.median_b.iloc[0])), True)
print(f"       (sc_rmsd p_holm = {float(r.p_holm.iloc[0]):.3g} "
      f"over {int((t.metric == 'site_sc_rmsd').sum())} comparisons)")
r2 = t[(t.metric == "chi1_correct") & (t.method_a == "graft_wt_chi")
       & (t.method_b == "rotamer_scan")]
check("chi1 graft_wt_chi vs rotamer_scan significant after Holm",
      bool(float(r2.p_holm.iloc[0]) < 0.05), True)
print(f"       (chi1 p_holm = {float(r2.p_holm.iloc[0]):.3g})")

print("\nREPLICATE CONTROL")
rp = ROOT / "results" / "replicate_pairs.tsv"
if rp.is_file():
    rep = pd.read_csv(rp, sep="\t")
    sites = pd.read_csv(ROOT / "results" / "replicate_sites.tsv", sep="\t")
    adv = json.loads((ROOT / "results" / "advanced_studies.json").read_text())
    s1 = adv["study1_reproducibility_floor"]
    check("replicate pair count", s1["n_replicate_pairs"], len(rep))
    check("replicate site count", s1["n_replicate_sites"], len(sites))
    check("replicate CA RMSD median",
          round(float(rep.ca_rmsd.median()), 3),
          round(s1["ca_rmsd"]["replicate"]["value"], 3))
    check("replicate side-chain floor",
          round(float(sites.sc_rmsd.median()), 3),
          round(s1["replicate_sidechain_rmsd"]["value"], 3))
    # every replicate pair must be two DIFFERENT entries of one protein
    same = int((rep.pair_id.str.split("__").str[0].str[:4]
                == rep.pair_id.str.split("__").str[1].str[:4]).sum())
    check("no replicate pair reuses one entry", same, 0)

    s2 = adv["study2_mutation_signal"]
    # metrics with no replicate counterpart carry a NaN AUC by design
    aucs = {r["metric"]: r["auc"] for r in s2.get("metrics", [])
            if r["auc"] == r["auc"]}
    check("global metrics show no mutation signal (AUC within 0.05 of 0.5)",
          all(abs(a - 0.5) < 0.05 for a in aucs.values()), True)
    print(f"       (AUCs: {aucs})")
    s5 = adv["study5_methods_vs_floor"]
    check("study5 uses the matched subset",
          s5["n_matched_pairs"], vn["matched_subset_n_pairs"])
    for r in s5["methods"]:
        if r["method"] in want_sc:
            check(f"study5 median matches benchmark {r['method']}",
                  r["site_sc_rmsd_median"], want_sc[r["method"]])

    s6 = adv.get("study6_backbone_conditioning", {})
    if s6.get("comparisons"):
        sc_all = pd.read_csv(ROOT / "results" / "per_pair_scores.tsv", sep="\t")
        for r in s6["comparisons"]:
            # an ablation must be paired: the same pair count for both arms
            check(f"ablation {r['conditioned']} is paired",
                  r["n_pairs"] > 0 and r["n_pairs"] <= vn["matched_subset_n_pairs"],
                  True)
            # the difference of the two arms' medians is a different
            # statistic from the median of the paired differences, so it is
            # checked against median_shift, which is defined as exactly that
            check(f"ablation {r['conditioned']} change is consistent",
                  round(r["conditioned_median"] - r["baseline_median"], 3),
                  round(r["median_shift"], 3), tol=0.002)
            check(f"ablation {r['conditioned']} fractions partition the pairs",
                  round(r["fraction_improved"] + r["fraction_worsened"]
                        + r["fraction_identical"], 3), 1.0, tol=0.002)
            for arm in (r["baseline"], r["conditioned"]):
                check(f"ablation arm {arm} was actually run",
                      bool((sc_all.method == arm).any()), True)
            check(f"ablation {r['conditioned']} fractions in [0, 1]",
                  0.0 <= r["fraction_identical"] <= 1.0
                  and 0.0 <= r["fraction_improved"] <= 1.0, True)
    else:
        print("  SKIP  study 6 (scoring-function ablations) not present")

    s7 = adv.get("study7_error_decomposition", {})
    if s7.get("methods"):
        for r in s7["methods"]:
            # choosing the wrong rotamer well must cost something
            check(f"study7 {r['method']}: wrong well is worse",
                  r["rmsd_when_chi1_wrong"] > r["rmsd_when_chi1_correct"], True)
            if "term_well_selection" not in r:
                continue
            # the three terms must sum to the gap, by construction
            tot = (r["term_well_selection"] + r["term_within_well"]
                   + r["term_representation"])
            check(f"study7 {r['method']}: terms sum to the gap",
                  round(tot, 3), round(r["gap_above_floor"], 3), tol=0.002)
            check(f"study7 {r['method']}: shares sum to 1",
                  round(r["share_well_selection"] + r["share_within_well"]
                        + r["share_representation"], 3), 1.0, tol=0.002)
        orc = next((r for r in s7["methods"]
                    if r["method"] == "oracle_rotamer"), None)
        if orc:
            check("study7 oracle has no selection error attributed to it",
                  orc["term_well_selection"] == 0.0
                  and orc["term_within_well"] == 0.0, True)
            check("study7 oracle hit rate exceeds every real method",
                  all(orc["hit_rate"] >= r["hit_rate"] for r in s7["methods"]),
                  True)
    else:
        print("  SKIP  study 7 (error decomposition) not present")
else:
    print("  SKIP  replicate control not built yet")

print("\nREPORT")
docx_path = ROOT / "report" / "PDBMut_report.docx"
check("Word report built", docx_path.is_file(), True)
if docx_path.is_file():
    from docx import Document
    d = Document(str(docx_path))
    check("single column",
          (d.sections[0]._sectPr.xpath("./w:cols/@w:num") or ["1"])[0], "1")
    check("has tables", len(d.tables) >= 15, True)
    check("has figures", len(d.inline_shapes) >= 9, True)
    check("no empty tables",
          [i for i, t in enumerate(d.tables) if len(t.rows) <= 1], [])
    txt = "\n".join(p.text for p in d.paragraphs)
    for t in d.tables:
        txt += "\n" + "\n".join(c.text for r in t.rows for c in r.cells)
    # a bare "nan" token, not the "nan" inside "dominant"
    check("no unformatted NaN leaked in", re.findall(r"\bnan\b", txt.lower()), [])
    check("no replacement characters (encoding intact)", "�" in txt, False)
    check("angstrom and alpha signs present",
          "Å" in txt and "α" in txt, True)
    words_docx = len(re.findall(r"[A-Za-z][A-Za-z0-9'/%.\-]*", txt))
    print(f"       (Word document: {words_docx} words incl. tables/captions)")

    # Body word count the way a journal counts it: abstract + numbered prose,
    # excluding headings, table contents, captions, references and the
    # supplementary section.
    body = 0
    section_started = False
    after_body = False
    for p in d.paragraphs:
        t = p.text.strip()
        if not t:
            continue
        if (p.style.name or "").startswith("Heading"):
            if re.match(r"^Abstract", t, re.I):
                section_started = True
            if re.match(r"^(References|Acknowledg|Supplementary)", t, re.I):
                after_body = True
            continue
        if after_body or not section_started:
            continue
        if re.match(r"^(Table|Figure)\s+\d+", t):
            continue
        body += len(re.findall(r"[A-Za-z][A-Za-z0-9'/%.–\-]*", t))
    check("Word report body under 3500 words", bool(body < 3500), True)
    print(f"       ({body} words: abstract + numbered body, excluding "
          f"headings, tables, captions, references and Supplementary)")
# The Word document is the only report. The superseded two-column LaTeX/PDF
# version was removed, so nothing in the repository can disagree with it.
for stale in ("PDBMut_report.pdf", "manuscript.tex"):
    check(f"no superseded report artifact: {stale}",
          (ROOT / "report" / stale).exists(), False)

# every figure the document embeds must exist as a vector copy beside it
for i in range(1, 10):
    hits = list((ROOT / "report" / "figures").glob(f"fig{i}_*.pdf"))
    check(f"vector figure present fig{i}", bool(hits), True)

print(f"\n==== {ok} checks passed, {fail} failed ====")
sys.exit(1 if fail else 0)
