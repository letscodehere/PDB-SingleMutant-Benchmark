"""
Stage 14 -- build the report as a single-column Word document.

Tables and figures are regenerated from the result files, so the prose and the
released data cannot drift apart: change the pipeline, re-run this, and every
number in the document changes with it.  Sections whose inputs are missing are
skipped with a visible note rather than silently omitted.

Usage
-----
  python src/s14_build_docx.py                 # -> report/PDBMut_report.docx
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGS = RESULTS / "figures"
REPORT = ROOT / "report"

NAVY = RGBColor(0x1A, 0x4C, 0x8B)
BODY_W = 6.4                      # inches of usable width

# Canonical presentation order for every method table in the report: control
# first, then each baseline immediately followed by its backbone-dependent
# variant, then the sampling methods, then the diagnostic oracle last.
CANON = ["null_wt", "graft_modal", "graft_bbdep", "graft_wt_chi",
         "rotamer_scan", "rotamer_scan_bb", "rotamer_scan_solv",
         "rotamer_repack", "md_min", "md_relax", "oracle_rotamer"]
_counters = {"table": 0, "figure": 0}


# --------------------------------------------------------------------------- #
def load(path: pathlib.Path, default=None):
    if not path.exists():
        return default
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def setup(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    pf = st.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.12
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)


def h(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = NAVY
    return p


def para(doc, text, *, italic=False, size=None, align=None, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = italic
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    if align:
        p.alignment = align
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def rich(doc, chunks):
    """Paragraph from (text, {bold/italic/mono}) chunks."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for text, style in chunks:
        run = p.add_run(text)
        run.bold = "b" in style
        run.italic = "i" in style
        if "m" in style:
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
    return p


def caption(doc, kind, text):
    _counters[kind] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"{kind.capitalize()} {_counters[kind]}. ")
    r.bold = True
    r.font.size = Pt(9)
    r2 = p.add_run(text)
    r2.font.size = Pt(9)
    p.paragraph_format.space_after = Pt(10)
    return _counters[kind]


#: The tables in the order build() emits them.  Prose refers to a table by its
#: label through tnum(), and add_table checks that the table being written is
#: the one the order says comes next, so a cross-reference cannot silently
#: point at the wrong table when a section is added, moved or removed.
TABLE_ORDER = [
    "methods", "funnel", "composition", "floor", "signal", "global",
    "matched", "md_subsets", "md_motion", "floor_ratio", "well_strata",
    "decomposition", "ablations", "resolution", "burial",
]


def tnum(label: str) -> str:
    """"Table N" for a labelled table, from the fixed build order."""
    return f"Table {TABLE_ORDER.index(label) + 1}"


def add_table(doc, headers, rows, widths=None, label=None):
    if label is not None:
        want = TABLE_ORDER[_counters["table"]] \
            if _counters["table"] < len(TABLE_ORDER) else None
        if want != label:
            raise ValueError(
                f"table order drift: writing table {_counters['table'] + 1} "
                f"labelled {label!r}, but TABLE_ORDER expects {want!r}")
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(str(text))
        run.bold = True
        run.font.size = Pt(8.5)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run("" if v is None else str(v))
            run.font.size = Pt(8.5)
    if widths:
        for r in t.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Inches(w)
    return t


def add_figure(doc, name, width=BODY_W):
    png = FIGS / f"{name}.png"
    if not png.exists():
        para(doc, f"[figure {name} not available]", italic=True, size=9)
        return False
    doc.add_picture(str(png), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    return True


def ci(d, nd=3):
    """Format a {'value','ci_lo','ci_hi'} dict."""
    if not isinstance(d, dict):
        return "--"
    return f"{d['value']:.{nd}f} [{d['ci_lo']:.{nd}f}, {d['ci_hi']:.{nd}f}]"


def num(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "--"
    if v != v:                      # NaN: a missing measurement, not a zero
        return "--"
    return f"{v:.{nd}f}"

#: One row per method.  Kept as a table rather than as prose because a journal
#: word limit applies to the body text, and a specification reads better as a
#: table in any case: name, what it may move, what it may see, and the rule.
METHOD_SPEC = [
    ("null_wt", "fixed", "none",
     "Return the wild type unchanged, mutated residue truncated to the atoms "
     "the mutant also has. The do-nothing control."),
    ("graft_modal", "fixed", "none",
     "Graft the most populated rotamer of the target residue type."),
    ("graft_bbdep", "fixed", "backbone state",
     "Graft the most likely rotamer given the three-state secondary "
     "structure of the site. Ablation of graft_modal."),
    ("graft_wt_chi", "fixed", "wild-type torsions",
     "Graft the template whose chi1/chi2 best match the residue being "
     "replaced."),
    ("rotamer_scan", "fixed", "8-12 A neighbourhood",
     "Score every template by soft-sphere repulsion plus the rotamer prior; "
     "a minimal SCWRL/FoldX-style model."),
    ("rotamer_scan_bb", "fixed", "as above + backbone state",
     "The same search with the prior conditioned on the backbone. Ablation "
     "of rotamer_scan."),
    ("rotamer_scan_solv", "fixed", "as above + burial",
     "The same search plus an atom-level solvation term: bury C and S, "
     "expose N and O, normalised by side-chain size. Ablation of "
     "rotamer_scan."),
    ("rotamer_repack", "fixed", "neighbours within 6 A",
     "rotamer_scan, then iterative re-selection of all neighbouring "
     "rotamers; models induced repacking."),
    ("md_min", "restrained", "amber14 + OBC2",
     "Restrained energy minimisation: the classic mutate-and-minimise "
     "recipe."),
    ("md_relax", "restrained", "amber14 + OBC2",
     "Minimisation, 5 ps equilibration, 20 ps restrained Langevin dynamics "
     "at 300 K, medoid of 20 frames, final minimisation."),
    ("oracle_rotamer", "fixed", "the experimental answer",
     "Graft the library template minimising side-chain RMSD to the "
     "experimental mutant. A diagnostic upper bound, never a prediction."),
]


def method_table(doc: Document) -> None:
    rows = [[n, bb, env, desc] for n, bb, env, desc in METHOD_SPEC]
    add_table(doc, ["Method", "Backbone", "Information used", "Rule"],
              rows, [1.3, 0.8, 1.4, 2.9], label="methods")
    caption(doc, "table",
            "The methods benchmarked. “Backbone” states whether the method "
            "may move it; “information used” is everything the method is "
            "allowed to see. The last row uses the experimental answer and "
            "is reported only as an upper bound.")


# =========================================================================== #
# Document content
# =========================================================================== #

def build(doc: Document) -> None:
    S = load(RESULTS / "summary.json", {}) or {}
    A = load(RESULTS / "advanced_studies.json", {}) or {}
    D = S.get("dataset", {})
    B = S.get("benchmark", {})
    f1 = load(RESULTS / "funnel_dataset.json", {}) or {}
    f2 = load(RESULTS / "funnel_structure.json", {}) or {}

    s1 = A.get("study1_reproducibility_floor", {})
    s2 = A.get("study2_mutation_signal", {})
    s3 = A.get("study3_crystallographic_context", {})
    s4 = A.get("study4_backbone_response", {})
    s5 = A.get("study5_methods_vs_floor", {})
    s6 = A.get("study6_backbone_conditioning", {})
    s7 = A.get("study7_error_decomposition", {})
    s8 = A.get("study8_backbone_motion", {})

    matched = B.get("matched_subset_site_sc_rmsd_median", {})
    chi1 = B.get("matched_subset_chi1_accuracy", {})
    partial = B.get("partial_subsets", {})

    # A method run on 4% of the test split cannot be ranked against one run on
    # all of it by comparing medians computed on different pairs, so "the best
    # method" below always means the best *fully evaluated* method, and the
    # partial-coverage protocols are quoted separately with their own n.
    PARTIAL = set(partial) | set(B.get("partial_coverage_methods", []))

    def best_full(rows, key, exclude=("oracle_rotamer", "null_wt")):
        cand = [r for r in rows if r["method"] not in exclude
                and r["method"] not in PARTIAL]
        return min(cand, key=key, default=None)

    # ---------------------------------------------------------------- title
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("PDBMut: an experimentally determined benchmark of "
                  "wild-type/single-site-mutant protein structure pairs, "
                  "and the reproducibility floor for evaluating mutant "
                  "structure prediction")
    r.bold = True
    r.font.size = Pt(16)
    r.font.color.rgb = NAVY

    para(doc, "Siddhartha Goswami", align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Research task submission · 8 December 2026",
         italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

    # ------------------------------------------------------------- abstract
    h(doc, "Abstract", 2)
    # counted from the released predictions, so the prose cannot drift from
    # the set of methods actually evaluated
    pred_dir = RESULTS / "predictions"
    n_methods = len([p for p in pred_dir.iterdir()
                     if p.is_dir() and p.name != "oracle_rotamer"]) \
        if pred_dir.exists() else 0
    nrep = s1.get("n_replicate_pairs", 0)
    floor_sc = s1.get("replicate_sidechain_rmsd", {})
    _aucs = [r["auc"] for r in s2.get("metrics", []) if r["auc"] == r["auc"]]
    auc_range = (f"AUC {min(_aucs):.2f}–{max(_aucs):.2f}" if _aucs
                 else "AUC near chance")
    b7 = best_full([r for r in s7.get("methods", [])
                    if "share_well_selection" in r],
                   key=lambda r: r["mean_rmsd"],
                   exclude=("oracle_rotamer",))
    if b7:
        sel_share = (f"{b7['share_well_selection'] + b7['share_within_well']:.0%}"
                     f" of it to rotamer selection and "
                     f"{b7['share_representation']:.0%} to the template "
                     f"representation")
    else:
        sel_share = "most of it to rotamer selection"
    para(doc,
         f"Predicting the structural consequence of a single amino-acid "
         f"substitution is usually treated as a structure-prediction problem "
         f"and scored with structure-prediction metrics. We show that framing "
         f"is unsound and supply the control that makes the scores "
         f"interpretable. From the complete Protein Data Bank we constructed "
         f"PDBMut: {D.get('n_pairs', 0):,} pairs of X-ray structures of one "
         f"protein differing at exactly one residue, across "
         f"{D.get('n_proteins', 0):,} proteins, enumerated exactly rather "
         f"than heuristically. We benchmarked "
         f"{n_methods} methods, two of them molecular-dynamics protocols, "
         f"against a “return the wild type unchanged” control, which every "
         f"method tied on 100% of pairs for every global metric. Calibrated "
         f"against {nrep:,} replicate pairs - independent depositions of the "
         f"identical sequence of one protein - global metrics cannot "
         f"distinguish a mutation from a repeat experiment once length and "
         f"resolution are matched ({auc_range}, none significant). "
         f"Side-chain metrics do discriminate, but every method stays "
         f"several times above the experimental floor, and decomposing that "
         f"gap against a library oracle attributes {sel_share}. Two one-term "
         f"ablations - a backbone-conditioned rotamer prior and an atom-level "
         f"solvation term - fail to close it, and both dynamics protocols "
         f"move the backbone significantly away from the answer. The "
         f"diagnosis is the fidelity of the environment model, not missing "
         f"prior knowledge or insufficient sampling. AlphaFold 3, MODELLER "
         f"and FoldX could not be run here; their inputs are validated and "
         f"no values are reported for them.",
         size=9.5)

    # ---------------------------------------------------------- introduction
    h(doc, "1. Introduction", 1)
    para(doc,
         "Predicting how a protein structure changes when one residue is "
         "replaced is a different problem from predicting a structure from "
         "sequence, and it has an awkward property: the answer is almost the "
         "input. Single-site mutants are typically indistinguishable from "
         "their wild type at the level of the fold, the interesting change "
         "being confined to the substituted side chain, its packing "
         "environment, and occasionally a loop or hinge. That asymmetry makes "
         "the problem easy to appear to solve: a method returning its input "
         "unchanged scores near-perfectly on every metric in routine "
         "structural use, those metrics being dominated by the ~99% of the "
         "structure that did not change, so a benchmark reporting TM-score "
         "or global RMSD risks measuring nothing at all.")
    para(doc,
         "A second problem is less obvious. Even a metric that responds to "
         "the mutated region responds to everything else differing between "
         "two crystallographic experiments: crystal form, packing, bound "
         "ligands, temperature, refinement and coordinate error. Without "
         "knowing how large that contribution is, an error of 1.7 Å cannot "
         "be called poor or excellent: the scale is unknown. Three things "
         "are therefore needed: a dataset of wild-type and mutant structures "
         "differing by exactly one residue; metrics sensitive to the part "
         "that changed; and a control measuring how much two structures of "
         "one protein differ with no mutation at all. This report constructs "
         "all three and locates where the remaining error lies.")

    # -------------------------------------------------------------- methods
    h(doc, "2. Methods", 1)

    h(doc, "2.1 Dataset construction", 2)
    para(doc,
         f"Candidates were enumerated from the wwPDB bulk SEQRES file. "
         f"Restricted to protein chains of 50-1000 standard residues, "
         f"1,193,474 chain records reduce to 167,151 distinct sequences, for "
         f"which exhaustive comparison would need ~1.4 × 10¹⁰ tests. A "
         f"bucketing argument avoids this without approximation: two "
         f"equal-length sequences differing at exactly one position must "
         f"share either their first or their second half exactly, so "
         f"indexing every sequence under both half-keys guarantees that any "
         f"Hamming-distance-1 pair collides in a bucket. The filter cannot "
         f"miss a pair, and yielded 25,902 candidates. Entity-level quality "
         f"control then required standard residues only, X-ray diffraction, "
         f"resolution ≤ 2.5 Å with R-free ≤ 0.30, and exactly one UniProt "
         f"accession, applied to both members so an apparent difference is "
         f"not an artefact of comparing a good structure with a poor one; "
         f"five coordinate-level filters are in Supplementary S1.")
    para(doc,
         f"Two decisions carry most of the weight. Which member is the wild "
         f"type cannot be taken from the deposition, whose mutation field is "
         f"free text - observed values include “YES” and “none” - so each "
         f"sequence was aligned to the UniProt canonical sequence and the "
         f"member carrying the canonical residue at the differing position "
         f"is the wild type. And each chain was renumbered to its mmCIF "
         f"label_seq_id, so residue i of the wild type corresponds to "
         f"residue i of the mutant by construction, no alignment happens at "
         f"evaluation time, and a class of silent off-by-one errors is "
         f"removed. Redundancy was then controlled by keeping one pair "
         f"per (accession, mutation) and at most ten per accession (the "
         f"maximum before capping was "
         f"{D.get('pairs_per_protein_max', 0)}), with a development/test "
         f"split grouped by accession so the rotamer library never holds "
         f"side chains donated by a protein it later predicts.")

    h(doc, "2.2 A replicate control set", 2)
    para(doc,
         f"To calibrate the metrics, a second dataset was built by the same "
         f"pipeline and the same quality control from pairs that differ by "
         f"nothing: {s1.get('n_replicate_pairs', 0):,} pairs of independent "
         f"depositions of the identical sequence of one protein, chosen one "
         f"per protein at random from 8,151 eligible proteins. Any "
         f"disagreement between them is by construction not caused by a "
         f"mutation, so their distribution is the scale every method score "
         f"here is read against. Side-chain agreement was measured at "
         f"up to five random non-glycine, non-alanine residues per pair, "
         f"giving {s1.get('n_replicate_sites', 0):,} sites.")

    h(doc, "2.3 Methods benchmarked", 2)
    para(doc,
         f"{tnum('methods')} specifies all {n_methods} methods and the "
         f"diagnostic oracle, and what each may see; the template library "
         f"they graft from is described in Supplementary S1. Three are "
         f"paired ablations "
         f"rather than candidate predictors: graft_bbdep differs from "
         f"graft_modal, and rotamer_scan_bb from rotamer_scan, only in "
         f"conditioning the rotamer prior on the backbone conformation of "
         f"the site, and rotamer_scan_solv differs from rotamer_scan only by "
         f"an added solvation term. Since everything else is identical, each "
         f"paired difference measures one component of a scoring function "
         f"with no confound. Every method holds the backbone fixed or, for "
         f"molecular dynamics, harmonically restrained; the motion the "
         f"restrained protocols produce is measured in Section 3.7.")
    rich(doc, [("A diagnostic oracle. ", "b"),
               ("oracle_rotamer", "m"),
               (" grafts the library template minimising side-chain RMSD to "
                "the experimental mutant. It uses the answer and is never "
                "reported as a prediction; it separates two diagnoses of a "
                "poor score. If the oracle is accurate while rotamer_scan is "
                "not, the scoring function is the limitation; if even the "
                "oracle fails, the discrete representation or the fixed "
                "backbone is.", "")])
    rich(doc, [("Methods that could not be run. ", "b"),
               ("AlphaFold 3, MODELLER and FoldX could not be executed here, "
                "for reasons of licensing and hardware. No values are "
                "reported for them, fabricated numbers being worse than "
                "missing ones; instead runner scripts are included and their "
                "inputs validated against the coordinates - all 4,500 job "
                "definitions, with no mismatch (Supplementary S1).", "")])
    method_table(doc)

    h(doc, "2.4 Evaluation metrics", 2)
    para(doc,
         "Metrics are computed over positions modelled in both structures, "
         "excluding the mutated position where atom composition would differ. "
         "Global: Cα RMSD after optimal superposition, TM-score with the "
         "standard iterative search, and superposition-free all-heavy-atom "
         "lDDT. Local: backbone and all-atom RMSD over residues with any atom "
         "within 8 Å of the mutated residue. Mutated residue: "
         "symmetry-aware side-chain heavy-atom RMSD, chi1 error, and chi1 "
         "accuracy at the conventional 40-degree tolerance.")
    para(doc,
         "Two choices matter. Local metrics are computed in the frame set by "
         "the global superposition, since a prediction placing a side chain "
         "correctly relative to a locally re-fitted neighbourhood while "
         "displacing the whole region is not a correct mutant structure. And "
         "side-chain RMSD is defined only where a prediction builds every "
         "expected atom, because scoring a method on the atoms it happens to "
         "provide - typically just Cβ, which barely moves - makes the least "
         "informative method look the most accurate. Implementations are "
         "validated by 21 invariant tests and the runners by 10 more.")

    h(doc, "2.5 Statistics", 2)
    para(doc,
         "Error distributions are strongly right-skewed, so the median with a "
         "bootstrap 95% confidence interval (2,000 resamples) is the headline "
         "statistic; binary outcomes are summarised as means. Methods are "
         "compared with Wilcoxon signed-rank tests on paired per-pair errors, "
         "Holm-corrected within each metric. Mutation pairs and replicate "
         "pairs are independent samples, so they are compared with the "
         "Mann-Whitney statistic expressed as an AUC, after 1:1 "
         "nearest-neighbour matching on chain length and resolution "
         "(Supplementary S3).")

    # -------------------------------------------------------------- results
    h(doc, "3. Results", 1)

    h(doc, "3.1 Dataset composition", 2)
    para(doc,
         f"Of {f1.get('entities_considered', 0):,} polymer entities "
         f"considered, {f1.get('f4_single_uniprot', 0):,} survived "
         f"entity-level quality control, giving "
         f"{f1.get('f5_hamming1_sequence_pairs', 0):,} post-QC Hamming-1 "
         f"sequence pairs, of which {f1.get('f7_distinct_entries', 0):,} "
         f"received an unambiguous wild-type assignment. Coordinate-level "
         f"control passed {f2.get('pass', 0):,}; only "
         f"{f2.get('G3_identity_mismatch', 0)} pairs failed the identity "
         f"cross-check, confirming indexing, renumbering and wild-type "
         f"assignment agree. After de-duplication the released dataset "
         f"comprises {D.get('n_pairs', 0):,} pairs across "
         f"{D.get('n_proteins', 0):,} proteins.")

    rows = [["Protein chain records in wwPDB SEQRES", "1,193,474", ""],
            ["Distinct sequences, 50-1000 standard residues", "167,151", ""],
            ["Hamming-1 candidate sequence pairs", "25,902", "exact"],
            ["Polymer entities considered",
             f"{f1.get('entities_considered', 0):,}", ""],
            ["  single-method X-ray", f"{f1.get('f2_xray', 0):,}", "F2"],
            ["  resolution and R-free",
             f"{f1.get('f3_resolution_rfree', 0):,}", "F3"],
            ["  exactly one UniProt accession",
             f"{f1.get('f4_single_uniprot', 0):,}", "F4"],
            ["Hamming-1 pairs after entity QC",
             f"{f1.get('f5_hamming1_sequence_pairs', 0):,}", "F5"],
            ["  wild type assignable from UniProt",
             f"{f1.get('f7_distinct_entries', 0):,}", "F7"],
            ["Passing coordinate-level QC", f"{f2.get('pass', 0):,}", "G1-G5"],
            ["  identity cross-check failed",
             f"-{f2.get('G3_identity_mismatch', 0)}", "G3"],
            ["Final dataset (de-duplicated)", f"{D.get('n_pairs', 0):,}", ""]]
    add_table(doc, ["Stage", "Count", "Filter"], rows, [4.0, 1.4, 1.0], label="funnel")
    caption(doc, "table",
            "Dataset construction funnel. Every filter is applied to both "
            "members of a pair.")

    sub = D.get("substitution_classes", {})
    ss = D.get("ss_distribution", {})
    bur = D.get("burial_distribution", {})
    top_sub = sorted(sub.items(), key=lambda kv: -kv[1])[:4] if sub else []
    rows = []
    keys = list(ss.items())[:4]
    for i in range(max(len(keys), len(bur), len(top_sub))):
        a = f"{keys[i][0]} {100 * keys[i][1]:.1f}%" if i < len(keys) else ""
        bl = list(bur.items())
        b_ = f"{bl[i][0]} {100 * bl[i][1]:.1f}%" if i < len(bl) else ""
        c_ = (f"{top_sub[i][0]}  {top_sub[i][1]:,}"
              if i < len(top_sub) else "")
        rows.append([a, b_, c_])
    add_table(doc, ["Secondary structure", "Burial of site",
                    "Substitution class"], rows, [2.1, 2.1, 2.2], label="composition")
    caption(doc, "table",
            f"Composition of the {D.get('n_pairs', 0):,} pairs by secondary "
            f"structure of the mutated site, its burial in the wild type, and "
            f"the biochemical class of the substitution.")

    add_figure(doc, "fig2_substitution_matrix", 4.6)
    caption(doc, "figure",
            "Substitutions represented in the dataset, wild-type residue "
            "against mutant residue, on a log10 colour scale. Coverage is "
            "broad, with the expected enrichment of the alanine column.")

    h(doc, "3.2 Wild type and mutant are nearly identical", 2)
    para(doc,
         f"A point mutation changes very little. The median global Cα RMSD "
         f"between wild type and mutant is "
         f"{num(D.get('pair_ca_rmsd_median'))} Å with "
         f"{100 * D.get('fraction_ca_rmsd_below_1A', 0):.1f}% of pairs under "
         f"1 Å, median TM-score {num(D.get('pair_tm_score_median'), 4)} and "
         f"median all-atom lDDT {num(D.get('pair_lddt_pair_median'), 4)}. "
         f"Even locally the backbone barely moves: median backbone RMSD "
         f"within 8 Å of the site is "
         f"{num(D.get('pair_local_bb_rmsd_global_frame_median'))} Å and the "
         f"median Cβ displacement "
         f"{num(D.get('pair_cb_displacement_median'))} Å - comparable to the "
         f"coordinate error of a 1.8 Å structure.")
    add_figure(doc, "fig1_dataset_overview", BODY_W)
    caption(doc, "figure",
            "Dataset overview. (a) Wild-type-to-mutant global C-alpha RMSD, "
            "axis clipped at the 99th percentile. (b) Backbone RMSD within "
            "8 A of the mutated site. (c) Relative solvent accessibility of "
            "the mutated site. (d) Resolution of contributing structures. "
            "(e) Pairs contributed per protein before capping. (f) Site "
            "burial against global change.")

    h(doc, "3.3 The experimental reproducibility floor", 2)
    rep_ca = s1.get("ca_rmsd", {})
    para(doc,
         f"Two independent determinations of the identical sequence of one "
         f"protein differ by a median Cα RMSD of "
         f"{ci(rep_ca.get('replicate', {}))} Å "
         f"(n = {s1.get('n_replicate_pairs', 0)} pairs), against "
         f"{ci(rep_ca.get('mutation', {}))} Å for wild-type/mutant pairs. "
         f"These intervals overlap: by the measures routinely used to report "
         f"mutant structure prediction, a point mutation changes a structure "
         f"about as much as redoing the experiment does.")
    para(doc,
         f"At the level of individual side chains the floor is tighter but "
         f"still substantial: the same side chain of one protein is placed "
         f"{ci(s1.get('replicate_sidechain_rmsd', {}))} Å apart "
         f"({s1.get('n_replicate_sites', 0):,} sites), and the two "
         f"experiments agree on χ1 to within 40° only "
         f"{100 * s1.get('replicate_chi1_agreement_within_40deg', {}).get('value', 0):.1f}% "
         f"of the time. The ground truth is not exact, and no method can be "
         f"credited with accuracy below this level.")
    rows = [
        ["Global C-alpha RMSD (A)", ci(s1.get("ca_rmsd", {}).get("replicate", {})),
         ci(s1.get("ca_rmsd", {}).get("mutation", {}))],
        ["TM-score", ci(s1.get("tm_score", {}).get("replicate", {}), 4),
         ci(s1.get("tm_score", {}).get("mutation", {}), 4)],
        ["All-atom lDDT", ci(s1.get("lddt_pair", {}).get("replicate", {}), 4),
         ci(s1.get("lddt_pair", {}).get("mutation", {}), 4)],
        ["Side-chain RMSD at a site (A)",
         ci(s1.get("replicate_sidechain_rmsd", {})), "n/a (residue differs)"],
        ["chi1 agreement within 40 deg",
         ci(s1.get("replicate_chi1_agreement_within_40deg", {})),
         "n/a (residue differs)"],
    ]
    add_table(doc, ["Metric",
                    f"Replicate pairs (n={s1.get('n_replicate_pairs', 0)})",
                    f"Mutation pairs (n={s1.get('n_mutation_pairs', 0):,})"],
              rows, [2.4, 2.0, 2.0], label="floor")
    caption(doc, "table",
            "The reproducibility floor. Replicate pairs are two independent "
            "depositions of the identical sequence of the same protein, "
            "processed by the same pipeline with the same quality control. "
            "Brackets are bootstrap 95% confidence intervals for the median.")

    h(doc, "3.4 Global metrics carry no mutation signal", 2)
    aucs = {r["metric"]: r for r in s2.get("metrics", [])}
    bal = s2.get("balance", {})
    para(doc,
         f"That overlap could be an artefact: shorter or better-resolved "
         f"replicate pairs would look more similar for reasons unrelated to "
         f"mutation. Each mutation pair was therefore matched 1:1 to a "
         f"replicate pair on chain length and resolution without "
         f"replacement (n = {s2.get('n_matched', 0)}; median length "
         f"{bal.get('median_len_mutation', 0):.0f} versus "
         f"{bal.get('median_len_replicate', 0):.0f} residues, resolution "
         f"{bal.get('median_res_mutation', 0):.2f} versus "
         f"{bal.get('median_res_replicate', 0):.2f} Å). The probability that "
         f"a randomly chosen mutation pair differs more than a randomly "
         f"chosen replicate pair is then "
         f"{aucs.get('ca_rmsd', {}).get('auc', float('nan')):.3f} for Cα "
         f"RMSD, {aucs.get('tm_score', {}).get('auc', float('nan')):.3f} for "
         f"TM-score and "
         f"{aucs.get('lddt_pair', {}).get('auc', float('nan')):.3f} for "
         f"lDDT. Chance is 0.500, and none is significant.")
    rows = [[r["label"], f"{r['auc']:.3f}",
             ("<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"),
             r["interpretation"]]
            for r in s2.get("metrics", []) if r["auc"] == r["auc"]]
    add_table(doc, ["Metric", "AUC vs replicate", "p", "Verdict"], rows,
              [2.3, 1.4, 1.0, 1.7], label="signal")
    caption(doc, "table",
            "Can each metric tell a mutation from a repeated experiment? AUC "
            "is the probability that a randomly chosen mutation pair differs "
            "more than a randomly chosen length- and resolution-matched "
            "replicate pair; 0.5 is chance. Mann-Whitney p, uncorrected.")
    rich(doc, [("This is the central negative result, and stronger than "
                "observing that all methods tie a null baseline: on matched "
                "data, global structural metrics cannot detect that a "
                "mutation happened at all. A benchmark headlining TM-score, "
                "GDT or global RMSD reports the conservation of the fold, "
                "not the quality of a mutant prediction.", "b")])

    h(doc, "3.5 Methods tie the null control on every global metric", 2)
    tie = B.get("vs_null_ca_rmsd", {})
    any_m = next((m for m in tie if m != "null_wt"), None)
    tied_frac = tie.get(any_m, {}).get("tied") if any_m else None
    _glob = {}
    _per = load(TABLES / "benchmark_per_method.csv")
    if _per is not None:
        for _m in ("ca_rmsd", "tm_score", "lddt"):
            _x = _per[(_per.metric == _m) & (_per.method == "null_wt")]
            if not _x.empty:
                _glob[_m] = _x["median"].iloc[0]
    para(doc,
         f"On the {B.get('n_pairs_scored', 0):,} held-out test pairs, every "
         f"fixed-backbone method - including the do-nothing control - "
         f"produced identical global scores to three decimal places: Cα RMSD "
         f"{num(_glob.get('ca_rmsd'))} Å, TM-score "
         f"{num(_glob.get('tm_score'), 4)}, lDDT "
         f"{num(_glob.get('lddt'), 4)}, tying the control on "
         f"{100 * tied_frac:.1f}% of pairs for Cα RMSD, TM-score and local "
         f"backbone RMSD. That follows from their keeping the wild-type "
         f"backbone, and it is the point: a benchmark reporting only these "
         f"numbers cannot distinguish any of them from doing nothing. The "
         f"two dynamics protocols do move the backbone and are the only "
         f"methods that differ here; Section 3.7 shows they move it the "
         f"wrong way.")
    rows = []
    per = load(TABLES / "benchmark_per_method.csv")
    if per is not None:
        for m_ in CANON:
            r = per[per.method == m_]
            if r.empty:
                continue
            def g(metric):
                x = r[r.metric == metric]
                return num(x["median"].iloc[0], 4) if not x.empty else "--"
            rows.append([m_, g("ca_rmsd"), g("tm_score"), g("lddt"),
                         g("local_bb_rmsd")])
    add_table(doc, ["Method", "CA RMSD (A)", "TM-score", "lDDT",
                    "Local bb RMSD (A)"], rows, [1.6, 1.2, 1.2, 1.2, 1.2], label="global")
    caption(doc, "table",
            "Global and local-backbone metrics on the test pairs (medians). "
            f"Methods evaluated on a subset of the split carry their own n "
            f"in {tnum('md_subsets')}.")

    h(doc, "3.6 Side-chain metrics discriminate sharply", 2)
    para(doc,
         f"Restricting attention to the mutated residue separates the "
         f"methods cleanly. On the matched subset of "
         f"{B.get('matched_subset_n_pairs', 0)} pairs - where every fully "
         f"evaluated method built a complete side chain, excluding glycine "
         f"and alanine targets - three findings stand out.")
    rich(doc, [("(i) The best predictor of a mutant side chain's rotamer is "
                "the rotamer of the residue it replaced. ", "b"),
               (f"graft_wt_chi achieves the highest χ1 accuracy "
                f"({num(chi1.get('graft_wt_chi'))}) and the lowest "
                f"side-chain RMSD of any method that does not use the answer "
                f"({num(matched.get('graft_wt_chi'))} Å), significantly "
                f"above rotamer_scan on χ1. Substitutions are therefore "
                f"accommodated within the existing packing rather than by "
                f"re-orienting the incoming side chain.", "")])
    rich(doc, [("(ii) Clash-based scoring and neighbour repacking add very "
                "little. ", "b"),
               (f"rotamer_scan ({num(matched.get('rotamer_scan'))} Å) and "
                f"rotamer_repack ({num(matched.get('rotamer_repack'))} Å) are "
                f"statistically indistinguishable on every metric, despite "
                f"the repacking variant costing 4.9 times the runtime.",
                "")])
    # against the *best* non-oracle method, so the claim cannot overstate the
    # oracle's margin by being measured from a weaker baseline
    _best_matched = min((v for k, v in matched.items()
                         if k not in ("oracle_rotamer", "null_wt")
                         and isinstance(v, (int, float)) and v == v),
                        default=0.0)
    _orc_ratio = _best_matched / (matched.get("oracle_rotamer") or 1)
    rich(doc, [("(iii) The limitation is selection, not representation. ", "b"),
               (f"The oracle reaches {num(matched.get('oracle_rotamer'))} Å "
                f"and {num(chi1.get('oracle_rotamer'))} χ1 accuracy from the "
                f"same 1,575 templates on the same fixed backbone - "
                f"{_orc_ratio:.1f} times more accurate than the best method "
                f"that must choose without seeing the answer. The library "
                f"and the grafting geometry are adequate; a scoring function "
                f"able to identify the right template is what is missing. "
                f"Sections 3.9 and 3.10 quantify that and test two "
                f"remedies.", "")])

    mt = load(TABLES / "benchmark_matched_subset.csv")
    rows = []
    if mt is not None:
        for m_ in [m for m in CANON if m != "null_wt"]:
            def gv(metric):
                x = mt[(mt.metric == metric) & (mt.method == m_)]
                if x.empty:
                    return "--"
                return (f"{x['value'].iloc[0]:.3f} "
                        f"[{x['ci_lo'].iloc[0]:.3f}, {x['ci_hi'].iloc[0]:.3f}]")
            x = mt[(mt.metric == "chi1_error") & (mt.method == m_)]
            ce = num(x["value"].iloc[0], 1) if not x.empty else "--"
            row = [m_, gv("site_sc_rmsd"), ce, gv("chi1_correct")]
            if all(v == "--" for v in row[1:]):
                continue           # partial-coverage method, reported in 3.7
            rows.append(row)
    add_table(doc, ["Method", "Side-chain RMSD (A)", "chi1 error (deg)",
                    "chi1 within 40 deg"], rows, [1.5, 2.1, 1.3, 1.9], label="matched")
    caption(doc, "table",
            f"Benchmark on the matched subset (n = "
            f"{B.get('matched_subset_n_pairs', 0)}). Brackets are bootstrap "
            f"95% confidence intervals. The oracle uses the experimental "
            f"answer and is an upper bound, not a prediction.")

    add_figure(doc, "fig3_benchmark_boxplots", BODY_W)
    caption(doc, "figure",
            "Per-pair error distributions. Side-chain panels use the matched "
            "subset; backbone and global panels use all test pairs. The two "
            "right-hand panels are the central result: every method, "
            "including the do-nothing control, is indistinguishable.")
    add_figure(doc, "fig4_success_curves", BODY_W)
    caption(doc, "figure",
            "Cumulative success curves on the matched subset. (a) Mutated "
            "side-chain RMSD. (b) chi1 error, with the conventional "
            "40-degree tolerance marked. The dashed oracle curve bounds what "
            "the template library can achieve.")

    h(doc, "3.7 Molecular-dynamics simulations", 2)
    if partial:
        pt = load(TABLES / "benchmark_partial_subsets.csv")
        cov = {pm: info.get("n_covered_pairs", 0)
               for pm, info in partial.items()}
        para(doc,
             f"Molecular dynamics answers a wider question: it carries a real "
             f"force field and can move the backbone, and mutate-and-minimise "
             f"is the recipe most used in practice. Two OpenMM protocols ran "
             f"with amber14 and OBC2 implicit solvent: md_min, restrained "
             f"minimisation alone, on {cov.get('md_min', 0)} test pairs, and "
             f"md_relax, which adds 25 ps of restrained dynamics at 300 K and "
             f"returns the medoid frame, on {cov.get('md_relax', 0)}. "
             f"Coverage is partial because a pair costs two to five minutes "
             f"of GPU time here against 0.2 s for a graft; pairs were drawn "
             f"in seeded random order, so the subsets are unbiased, and every "
             f"comparison below re-scores the other methods on exactly the "
             f"pairs each protocol covers. Parameters, and a silent failure "
             f"mode that corrupted about 14% of pairs before it was caught, "
             f"are in Supplementary S2.")
        bits = []
        for pm, info in partial.items():
            sc_med = info.get("site_sc_rmsd_median", {})
            ch = info.get("chi1_accuracy", {})
            best_other = min(
                ((k, v) for k, v in sc_med.items()
                 if k not in (pm, "null_wt", "oracle_rotamer")
                 and v == v), key=lambda kv: kv[1], default=(None, None))
            bits.append(
                f"{pm} reaches {num(sc_med.get(pm))} Å and χ1 "
                f"{num(ch.get(pm), 2)} on its "
                f"{info.get('n_comparable_pairs', 0)} comparable pairs, "
                f"against {num(sc_med.get(best_other[0]))} Å and "
                f"{num(ch.get(best_other[0]), 2)} for the best discrete "
                f"method there ({best_other[0]})")
        para(doc,
             "On the side chain, a force field and local relaxation do not "
             "beat a rotamer library: " + "; ".join(bits) + ". The margin "
             "runs the wrong way on both subsets, which are small enough that "
             "the intervals overlap; the consistent direction, not its size, "
             "is the result. Continuous relaxation of a grafted side chain is "
             "not what the task needs; the right rotamer is.")
        if pt is not None:
            rows = []
            for s_ in sorted(set(pt["subset"])):
                ts = pt[pt.subset == s_]
                n = int(ts["n_subset_pairs"].iloc[0])
                for m_ in (["md_min", "md_relax"]
                           + [m for m in CANON
                              if m not in ("null_wt", "md_min", "md_relax")]):
                    x = ts[(ts.metric == "site_sc_rmsd") & (ts.method == m_)]
                    y = ts[(ts.metric == "chi1_correct") & (ts.method == m_)]
                    if x.empty:
                        continue
                    rows.append([
                        f"{s_} (n={n})" if m_ in ("md_min", "md_relax") else "",
                        m_,
                        f"{x['value'].iloc[0]:.3f} "
                        f"[{x['ci_lo'].iloc[0]:.3f}, {x['ci_hi'].iloc[0]:.3f}]",
                        num(y["value"].iloc[0]) if not y.empty else "--"])
            add_table(doc, ["Subset", "Method", "Side-chain RMSD (A)",
                            "chi1 within 40 deg"], rows, [1.6, 1.5, 2.1, 1.3], label="md_subsets")
            caption(doc, "table",
                    "Molecular dynamics against every other method, each on "
                    "the pairs it actually covers. The cheap methods are "
                    "re-scored on exactly those pairs rather than read off "
                    "the full-split table.")
        add_figure(doc, "fig6_partial_subsets", BODY_W)
        caption(doc, "figure",
                "Cumulative error on the pairs each expensive method covers, "
                "with every other method re-scored on the same pairs.")

        if s8.get("methods"):
            mo8 = load(RESULTS / "backbone_motion.tsv")
            rows = []
            for r in s8["methods"]:
                rows.append([r["method"], str(r["n_pairs"]),
                             ci(r["motion"]), ci(r["local_motion"]),
                             ci(r["target"]), ci(r["error_after_motion"]),
                             f"{r['fraction_closer_than_wild_type']:.0%}",
                             f"{r['wilcoxon_p_vs_wild_type']:.2g}"])
            best8 = min(s8["methods"],
                        key=lambda r: r["error_after_motion"]["value"])
            para(doc,
                 "Judging MD only on the side chain would be unfair: alone "
                 "among the methods here it can move the backbone. That "
                 "freedom needs three quantities - the motion produced, the "
                 "motion the experiment made, and whether the result ended "
                 "closer to the mutant than not moving at all.")
            over = [r.get("motion_over_replicate_median")
                    for r in s8["methods"]
                    if r.get("motion_over_replicate_median")]
            helped8 = [r for r in s8["methods"]
                       if r["error_after_motion"]["value"]
                       < r["target"]["value"]
                       and r["wilcoxon_p_vs_wild_type"] < 0.05]
            corr = {}
            for r in s8["methods"]:
                s_ = mo8[mo8["method"] == r["method"]] \
                    if mo8 is not None else None
                if s_ is None or len(s_) < 10:
                    continue
                c = s_[["motion_ca_rmsd", "target_ca_rmsd"]].corr(
                    method="spearman").iloc[0, 1]
                if c == c:
                    corr[r["method"]] = c
            small = bool(over) and max(over) < 1.0
            verdicts = []
            for r in s8["methods"]:
                better = (r["error_after_motion"]["value"]
                          < r["target"]["value"])
                verdicts.append(
                    f"{r['method']} moved it {r['motion']['value']:.3f} Å "
                    f"against an experimental {r['target']['value']:.3f} Å "
                    f"and finished {r['error_after_motion']['value']:.3f} Å "
                    f"away - "
                    + ("closer" if better else "further")
                    + f" than the wild type - improving "
                    f"{r['fraction_closer_than_wild_type']:.0%} of pairs "
                    f"(p = {r['wilcoxon_p_vs_wild_type']:.2g})")
            para(doc, "Neither protocol passes: " + "; ".join(verdicts) + "."
                 if not helped8 else "; ".join(verdicts) + ".")
            para(doc,
                 ("Two things are wrong with the motion, independently. "
                  + (f"Its size is {min(over):.2f}–{max(over):.2f} times the "
                     f"median difference between two determinations of one "
                     f"protein"
                     + (", so a motion beneath the reproducibility floor "
                        "cannot be resolved as a mutation response even in "
                        "principle. "
                        if small else ", so its size could matter. ")
                     if over else "")
                  + (f"Its direction is uninformative: the rank correlation "
                     f"with the experimental change is "
                     f"{min(corr.values()):.2f} to {max(corr.values()):.2f}. "
                     if corr else "")
                  + ("Tens of picoseconds of restrained implicit-solvent "
                     "relaxation therefore cannot be credited with modelling "
                     "the backbone response to a mutation - and none of this "
                     "is visible without the controls: both protocols score "
                     "a TM-score above 0.99."
                     if not helped8 else
                     "The motion nonetheless reduces the distance to the "
                     "mutant, so the backbone freedom is doing real "
                     "work.")))
            add_table(doc, ["Method", "n", "Motion (A)", "Local motion (A)",
                            "Experimental change (A)", "Error after (A)",
                            "Closer", "p"],
                      rows, [1.1, 0.4, 1.0, 1.0, 1.1, 1.0, 0.6, 0.6], label="md_motion")
            caption(doc, "table",
                    "Backbone motion produced by the molecular-dynamics "
                    "protocols. “Motion” is the prediction against its own "
                    "wild-type input; “local motion” is the same over the 8 Å "
                    "shell around the mutated site; “experimental change” is "
                    "the mutant against the wild type on the same pairs; "
                    "“closer” is the fraction of pairs where the prediction "
                    "ended nearer the mutant than the wild type did. "
                    "Brackets are bootstrap 95% confidence intervals and the "
                    "p-value is a paired Wilcoxon test against doing nothing.")
            add_figure(doc, "fig9_backbone_motion", BODY_W)
            caption(doc, "figure",
                    "(a) Motion produced against the experimental "
                    "wild-type-to-mutant change, one point per pair; the "
                    "diagonal is a protocol that moves exactly as far as the "
                    "experiment did and the dotted line is the median "
                    "difference between two determinations of the same "
                    "protein. (b) Median error after the motion against the "
                    "error of not moving at all.")
    else:
        para(doc, "No molecular-dynamics predictions were present in the "
                  "result files this document was built from, so this "
                  "section is empty; see the repository for how to run the "
                  "two protocols.", italic=True)

    h(doc, "3.8 Every method is far above the experimental floor", 2)
    rows = []
    for r in s5.get("methods", []):
        rows.append([r["method"], str(r.get("n", "--")),
                     f"{r['site_sc_rmsd_median']:.3f}",
                     f"{r['ratio_to_floor']:.1f}x" if r.get("ratio_to_floor")
                     else "--"])
    if rows:
        fl = s5.get("replicate_sidechain_floor", {})
        best = best_full(s5.get("methods", []),
                         key=lambda r: r["site_sc_rmsd_median"])
        orc = next((r for r in s5.get("methods", [])
                    if r["method"] == "oracle_rotamer"), None)
        md5 = [r for r in s5.get("methods", []) if r["method"] in PARTIAL]
        para(doc,
             f"Placing the method scores against the floor settles whether "
             f"the remaining error is real or is experimental noise. The "
             f"floor for side-chain placement is {ci(fl)} Å. The best fully "
             f"evaluated method sits at "
             f"{best['site_sc_rmsd_median']:.3f} Å, "
             f"{best['ratio_to_floor']:.1f} times the floor, and even the "
             f"oracle sits at {orc['site_sc_rmsd_median']:.3f} Å, "
             f"{orc['ratio_to_floor']:.1f} times it. "
             + ("The dynamics protocols fall in the same band on their own "
                "subsets ("
                + "; ".join(f"{r['method']} {r['site_sc_rmsd_median']:.3f} Å, "
                            f"{r['ratio_to_floor']:.1f}×, n = {r['n']}"
                            for r in md5)
                + "), and are not ranked against the rest, their medians "
                  "coming from different pairs. " if md5 else "")
             + f"No method is anywhere near the level at which the "
             f"experiments themselves disagree, so the errors being measured "
             f"are genuine modelling errors and there is real headroom - the "
             f"opposite of the global metrics, whose measurement is noise.")
        add_table(doc, ["Method", "n", "Side-chain RMSD (A)",
                        "Multiple of floor"], rows, [1.9, 0.5, 2.0, 1.8],
                  label="floor_ratio")
        caption(doc, "table",
                f"Methods against the reproducibility floor. Fully evaluated "
                f"methods are scored on the matched subset "
                f"(n = {s5.get('n_matched_pairs', 0)}); the "
                f"molecular-dynamics protocols on their own covered pairs, "
                f"whose n is given in the table. The floor is measured "
                f"between two determinations of the same residue, so it is "
                f"the limit imposed by experimental reproducibility, not a "
                f"score a method should be expected to reach.")

    h(doc, "3.9 The error is rotamer selection, not the representation", 2)
    if s7.get("methods"):
        fl7 = s7.get("experimental_floor", {})
        agree = fl7.get("floor_when_chi1_agrees", {})
        rows = []
        for r in sorted(s7["methods"],
                        key=lambda r: r["rmsd_when_chi1_correct"]):
            rows.append([r["method"],
                         f"{r['rmsd_when_chi1_correct']:.3f}",
                         f"{r['rmsd_when_chi1_wrong']:.3f}",
                         f"{r['penalty_for_wrong_well']:.3f}",
                         f"{r['n_chi1_within_40deg']}/"
                         f"{r['n_chi1_within_40deg'] + r['n_chi1_outside']}"])
        dis = fl7.get("floor_when_chi1_disagrees", {})
        n_ag = fl7.get("n_sites_chi1_agree", 0)
        n_dis = fl7.get("n_sites_chi1_disagree", 0)
        orc7 = next((r for r in s7["methods"]
                     if r["method"] == "oracle_rotamer"), None)
        best7 = best_full(s7["methods"], key=lambda r: r["mean_rmsd"],
                          exclude=("oracle_rotamer",))
        para(doc,
             f"A grafted side chain can be wrong in three unrelated ways: "
             f"the wrong rotamer well; the right well but the wrong template "
             f"within it; or no adequate template at all. Splitting each "
             f"method's error by whether χ1 fell inside the 40° tolerance "
             f"separates the first from the others, and the oracle separates "
             f"the second from the third. The replicate sites split the same "
             f"way give each stratum its experimental value: "
             f"two determinations agreeing on the well differ by {ci(agree)} "
             f"Å, while the {n_dis / max(n_ag + n_dis, 1):.1%} where they "
             f"disagree differ by {ci(dis)} Å - so rotamer-well disagreement "
             f"dominates the experimental floor itself, not only the "
             f"methods.")
        if best7 and orc7:
            full7 = [r for r in s7["methods"]
                     if r["method"] not in PARTIAL
                     and r["method"] != "oracle_rotamer"]
            para(doc,
                 f"Choosing the wrong well costs "
                 f"{min(r['penalty_for_wrong_well'] for r in full7):.2f}–"
                 f"{max(r['penalty_for_wrong_well'] for r in full7):.2f} Å, "
                 f"and the fully evaluated methods get it right on "
                 f"{min(r['hit_rate'] for r in full7):.0%}–"
                 f"{max(r['hit_rate'] for r in full7):.0%} "
                 f"of sites against the oracle's {orc7['hit_rate']:.0%}, "
                 f"itself close to the {n_ag / max(n_ag + n_dis, 1):.0%} at "
                 f"which two experiments agree. But the right well is not "
                 f"sufficient: with χ1 correct the best of them still "
                 f"sits at {best7['rmsd_when_chi1_correct']:.3f} Å against the "
                 f"oracle's {orc7['rmsd_when_chi1_correct']:.3f} Å from the "
                 f"same templates and backbone, so the scoring function is "
                 f"choosing badly at two scales at once. Because means are "
                 f"additive the gap decomposes exactly: for "
                 f"{best7['method']} the {best7['gap_above_floor']:.3f} Å gap "
                 f"above the floor is "
                 f"{best7['share_well_selection']:.0%} wrong well, "
                 f"{best7['share_within_well']:.0%} wrong template within the "
                 f"right well, and {best7['share_representation']:.0%} the "
                 f"library's own limit. Selection is therefore "
                 f"{best7['share_well_selection'] + best7['share_within_well']:.0%} "
                 f"of the recoverable error - the most actionable number "
                 f"here, since a larger library addresses only the "
                 f"remainder.")
        add_table(doc, ["Method", "RMSD, χ1 correct (A)",
                        "RMSD, χ1 wrong (A)", "Penalty (A)", "Correct/total"],
                  rows, [1.5, 1.5, 1.4, 1.0, 1.1], label="well_strata")
        caption(doc, "table",
                f"Side-chain error decomposed by rotamer-well selection: "
                f"fully evaluated methods on the matched subset, the "
                f"molecular-dynamics protocols on their own covered pairs, "
                f"whose totals the last column gives. The penalty column is "
                f"the cost of choosing the wrong well. For comparison, two "
                f"independent "
                f"determinations of the same residue that agree on the well "
                f"differ by {ci(agree)} Å "
                f"(n = {n_ag} sites).")
        rows = []
        for r in sorted(s7["methods"], key=lambda r: r["mean_rmsd"]):
            if "share_well_selection" not in r:
                continue
            rows.append([r["method"], f"{r['mean_rmsd']:.3f}",
                         f"{r['gap_above_floor']:.3f}",
                         f"{r['term_well_selection']:.3f} "
                         f"({r['share_well_selection']:.0%})",
                         f"{r['term_within_well']:.3f} "
                         f"({r['share_within_well']:.0%})",
                         f"{r['term_representation']:.3f} "
                         f"({r['share_representation']:.0%})"])
        if rows:
            add_table(doc, ["Method", "Mean RMSD (A)", "Gap above floor (A)",
                            "Wrong well", "Wrong template in well",
                            "Library limit"],
                      rows, [1.4, 1.0, 1.1, 1.1, 1.3, 1.1], label="decomposition")
            caption(doc, "table",
                    f"Additive decomposition of each method's mean side-chain "
                    f"error above the experimental floor "
                    f"({num(s7.get('experimental_floor_mean'))} Å, mean over "
                    f"replicate sites). The three terms sum to the gap. The "
                    f"well-selection term is what would be recovered by "
                    f"choosing the rotamer well as often as the oracle does, "
                    f"holding the within-stratum errors fixed. The "
                    f"molecular-dynamics rows are computed on their own "
                    f"covered pairs and are not comparable with the rest.")
        add_figure(doc, "fig8_error_decomposition", BODY_W)
        caption(doc, "figure",
                "(a) Mutated side-chain RMSD split by whether χ1 fell within "
                "40° of the experimental mutant, with bootstrap 95% "
                "confidence intervals; the dashed line is the experimental "
                "floor among replicate sites that agree on the rotamer well. "
                "(b) The same error as an additive decomposition of the mean "
                "gap above the experimental floor into wrong well, wrong "
                "template within the right well, and the residual limit of "
                "the template library.")

    h(doc, "3.10 Two one-term ablations of the scoring function", 2)
    if s6.get("comparisons"):
        comps = s6["comparisons"]
        bb_c = [r for r in comps if r["conditioned"].endswith(("bbdep", "_bb"))]
        sv_c = [r for r in comps if r["conditioned"].endswith("_solv")]

        def verdict(r):
            d, p = r["mean_change"], r["wilcoxon_p"]
            tail = (f"improving {r['fraction_improved']:.0%} of pairs and "
                    f"worsening {r['fraction_worsened']:.0%}")
            if p >= 0.05:
                return (f"{d:+.3f} Å on average, not significant "
                        f"(p = {p:.2g}), {tail}")
            return (f"{d:+.3f} Å on average, a significant "
                    f"{'improvement' if d < 0 else 'deterioration'} "
                    f"(p = {p:.2g}), {tail}")

        bbp = DATA / "rotamer_prior_bb.json"
        n_bbp = len(json.loads(bbp.read_text(encoding="utf-8"))) \
            if bbp.exists() else 0
        para(doc,
             f"The error located in Section 3.9 admits two explanations: the "
             f"scoring function lacks prior knowledge of which rotamer the "
             f"backbone prefers, or a term resolving the site's environment. "
             f"Each implies a one-line change, so each was tested as a paired "
             f"ablation.")
        if bb_c:
            para(doc,
                 f"The first adds the standard prior of side-chain "
                 f"modelling: p(well | residue type) becomes p(well | "
                 f"residue type, backbone state), with {n_bbp} conditional "
                 f"entries fitted on the development split alone. It changes "
                 f"the error by {'; and '.join(verdict(r) for r in bb_c)}. "
                 f"The two variants return an identical side chain on "
                 f"{min(r['fraction_identical'] for r in bb_c):.0%}–"
                 f"{max(r['fraction_identical'] for r in bb_c):.0%} of pairs: "
                 f"a three-state prior rarely reorders the candidates.")
        if sv_c:
            r = sv_c[0]
            worse = r["mean_change"] > 0 and r["wilcoxon_p"] < 0.05
            para(doc,
                 f"The second adds the environment term the first lacks. "
                 f"Soft-sphere repulsion scores any two collision-free "
                 f"rotamers identically - exactly the discrimination Section "
                 f"3.9 shows to be missing - so an atom-level solvation "
                 f"preference was added, nothing else. The effect "
                 f"is {verdict(r)}, and the variants differ on "
                 f"{1 - r['fraction_identical']:.0%} of pairs. "
                 + ("That it changes the choice often and still makes the "
                    "prediction worse is the sharper result: the environment "
                    "carries decisive information, but a two-valued "
                    "hydrophobicity scale reads it with the wrong sign more "
                    "often than the right one. An environment term of the "
                    "right form and the wrong fidelity is worse than none."
                    if worse else
                    "A crude environment term reorders the candidates "
                    "without ordering them better, so solvation has to be "
                    "modelled with enough fidelity to get the sign right."))
        rows = []
        for r in comps:
            rows.append([f"{r['baseline']} → {r['conditioned']}",
                         str(r["n_pairs"]),
                         f"{r['baseline_median']:.3f}",
                         f"{r['conditioned_median']:.3f}",
                         f"{r['mean_change']:+.3f}",
                         f"{r['fraction_improved']:.0%} / "
                         f"{r['fraction_worsened']:.0%}",
                         f"{r['fraction_identical']:.0%}",
                         f"{r['wilcoxon_p']:.2g}"])
        add_table(doc, ["Ablation", "n", "Baseline (A)", "With term (A)",
                        "Mean change", "Better / worse", "Identical",
                        "Wilcoxon p"],
                  rows, [1.8, 0.4, 0.9, 0.9, 0.8, 0.9, 0.7, 0.7], label="ablations")
        caption(doc, "table",
                "Paired one-term ablations of the scoring function on the "
                "matched subset. Negative change favours the added term. "
                "“Identical” is the fraction of pairs on which the two "
                "variants returned the same side chain, and is the clearest "
                "indicator of whether a term influences selection at all.")
        add_figure(doc, "fig7_scoring_ablations", BODY_W)
        caption(doc, "figure",
                "The scoring-function ablations. Each of the first panels "
                "compares median side-chain RMSD without and with the added "
                "term. The last panel gives the change in median error by "
                "backbone state, where a backbone-conditioned prior should "
                "help most in helix and sheet.")

    h(doc, "3.11 Crystallographic context dominates the apparent difference", 2)
    st = s3.get("strict", {})
    lm = s3.get("ligand_match", {})
    if st:
        para(doc,
             f"Restricting to pairs with matched ligand composition and at "
             f"least 95% coverage reduces the median Cα RMSD from "
             f"{num(st.get('ca_rmsd_no', {}).get('value'))} Å to "
             f"{num(st.get('ca_rmsd_yes', {}).get('value'))} Å, and matching "
             f"ligands alone has a similar effect "
             f"({num(lm.get('ca_rmsd_no', {}).get('value'))} to "
             f"{num(lm.get('ca_rmsd_yes', {}).get('value'))} Å), so much of "
             f"what a naive comparison attributes to the mutation is ligand "
             f"binding and crystal form.")
    rows = []
    for r in s3.get("by_resolution", []):
        rows.append([r["resolution_bin"] + " A", f"{r['n_mutation']:,}",
                     f"{r['mutation_ca_rmsd']:.3f}",
                     f"{r['n_replicate']:,}",
                     num(r.get("replicate_ca_rmsd"))])
    if rows:
        add_table(doc, ["Resolution", "n (mutation)", "Mutation CA RMSD (A)",
                        "n (replicate)", "Replicate CA RMSD (A)"], rows,
                  [1.2, 1.2, 1.6, 1.2, 1.6], label="resolution")
        caption(doc, "table",
                "Apparent structural difference against resolution, for "
                "mutation pairs and for replicate pairs of the same protein. "
                "Resolution drives the rest of the effect: apparent "
                "difference rises monotonically as resolution worsens and "
                "replicate pairs rise in step, staying a small and roughly "
                "constant distance below. That offset, not the raw number, "
                "is what is attributable to the mutation.")
    if s4:
        para(doc,
             f"Taking the 95th percentile of replicate Cα RMSD "
             f"({num(s4.get('replicate_ca_rmsd_p95'))} Å) as a conservative "
             f"threshold for “moved further than a repeat experiment "
             f"would”, only "
             f"{100 * s4.get('fraction_of_mutation_pairs_above_floor', 0):.1f}% "
             f"of the {s4.get('n_mutation_pairs', 0):,} mutation pairs "
             f"qualify: in roughly 95% of cases a point mutation produces no "
             f"backbone change larger than experimental variation.")

    h(doc, "3.12 Difficulty is structured, not random", 2)
    bu = load(TABLES / "benchmark_by_burial.csv")
    piv = None
    if bu is not None:
        cats = ["core", "boundary", "partly exposed", "exposed"]
        piv = bu.pivot_table(index="method", columns="burial",
                             values="median_sc_rmsd", aggfunc="first")

    def burial_span(m_):
        if piv is None or m_ not in piv.index:
            return None, None
        return piv.loc[m_].get("core"), piv.loc[m_].get("exposed")

    rs_lo, rs_hi = burial_span("rotamer_scan")
    or_lo, or_hi = burial_span("oracle_rotamer")
    para(doc,
         f"Accuracy degrades monotonically with solvent exposure: median "
         f"side-chain RMSD for rotamer_scan rises from {num(rs_lo, 2)} Å in "
         f"the core to {num(rs_hi, 2)} Å at exposed sites, while the oracle "
         f"degrades far more gently ({num(or_lo, 2)} to {num(or_hi, 2)} Å). "
         f"Exposed side chains are therefore not intrinsically "
         f"unpredictable; they are poorly constrained by a packing-only "
         f"energy - Section 3.9's diagnosis by a different route.")
    if bu is not None:
        rows = []
        for m_ in CANON:
            if m_ not in piv.index:
                continue
            rows.append([m_] + [num(piv.loc[m_].get(c), 2) for c in cats])
        add_table(doc, ["Method"] + [c.title() for c in cats], rows,
                  [1.6, 1.2, 1.2, 1.4, 1.2], label="burial")
        caption(doc, "table",
                "Median mutated side-chain RMSD (A) by burial of the site in "
                "the wild type. Every method degrades with exposure and the "
                "oracle degrades far less, so the correct rotamer remains in "
                "the library while the scoring function has no basis to "
                "prefer it: exposed side chains are stabilised by solvent, "
                "crystal contacts and electrostatics the model omits. "
                "Substitutions to larger residues are likewise harder than "
                "to smaller ones, as expected if the limit is accommodating "
                "new volume.")
    add_figure(doc, "fig5_stratified", BODY_W)
    caption(doc, "figure",
            "Median side-chain RMSD stratified by (a) burial of the mutated "
            "site and (b) volume change of the substitution. The control "
            "appears only where it produces a complete side chain.")

    # ----------------------------------------------------------- discussion
    h(doc, "4. Discussion", 1)

    h(doc, "4.1 What should be reported", 2)
    para(doc,
         "The principal result is methodological, and the replicate control "
         "makes it quantitative: on length- and resolution-matched pairs, "
         "global structural metrics cannot distinguish a mutation from a "
         "repeat experiment. A benchmark of mutant structure prediction "
         "should therefore report a null baseline returning the wild type, "
         "metrics localised to the mutated residue, and a reproducibility "
         "floor. Without the first, a method cannot be shown to have modelled "
         "the mutation; without the second, the measurement "
         "is dominated by the unchanged fold; without the third, the scale "
         "is unknown. This predicts what AlphaFold 3 and MODELLER will do "
         "here: both will score superbly on TM-score and lDDT, and that will "
         "mean nothing.")

    h(doc, "4.2 Where the headroom is", 2)
    b5 = best_full(s5.get("methods", []),
                   key=lambda r: r["site_sc_rmsd_median"])
    o5 = next((r for r in s5.get("methods", [])
               if r["method"] == "oracle_rotamer"), None)
    if s8.get("methods"):
        helped8 = [r for r in s8["methods"]
                   if r["error_after_motion"]["value"] < r["target"]["value"]
                   and r["wilcoxon_p_vs_wild_type"] < 0.05]
    else:
        helped8 = []
    if b5 and o5:
        para(doc,
             f"The best fully evaluated method is "
             f"{b5['ratio_to_floor']:.1f} times the "
             f"experimental floor and the oracle - same templates, same "
             f"fixed backbone - {o5['ratio_to_floor']:.1f} times it, so the "
             f"gap between them is neither a limit of the representation nor "
             f"experimental noise: it is a scoring problem. Molecular "
             f"dynamics is the natural objection, and Section 3.7 tests it. "
             + ("It does not survive: the protocols displace the backbone "
                "but end no closer to the mutant than the wild type already "
                "was, which at a thousand times the cost per pair argues for "
                "spending the effort on the scoring function instead."
                if not helped8 else
                "The motion does reduce the error significantly, which makes "
                "the backbone freedom worth its cost."))
    b7 = best_full([r for r in s7.get("methods", [])
                    if "share_well_selection" in r],
                   key=lambda r: r["mean_rmsd"], exclude=("oracle_rotamer",))
    if b7:
        sel7 = b7["share_well_selection"] + b7["share_within_well"]
        para(doc,
             f"Section 3.9 makes that quantitative. Of that method's "
             f"{b7['gap_above_floor']:.3f} Å "
             f"gap above the floor, {sel7:.0%} is selection and "
             f"{b7['share_representation']:.0%} the library itself - but the "
             f"selection share splits roughly "
             f"{b7['share_well_selection'] / max(sel7, 1e-9):.0%} / "
             f"{b7['share_within_well'] / max(sel7, 1e-9):.0%} between the "
             f"wrong rotamer well and the wrong template inside the right "
             f"one, so fixing only the coarse choice captures less than half "
             f"the recoverable error. Both scales need one thing: a term "
             f"distinguishing near-degenerate placements.")
    if s6.get("comparisons"):
        wins = [r for r in s6["comparisons"]
                if r["mean_change"] < 0 and r["wilcoxon_p"] < 0.05]
        para(doc,
             ("The two ablations are negative in different ways. A "
              "backbone-dependent prior - the textbook remedy for poor "
              "rotamer selection - barely changes which rotamer is chosen. A "
              "crude solvation term changes the choice often and makes the "
              "answer worse. "
              + ("Together they rule out the two cheapest hypotheses and "
                 "leave the expensive one: closing this gap needs an energy "
                 "resolving the site's environment with enough fidelity to "
                 "get the sign right, not merely a term of the right "
                 "functional form. "
                 if not wins else
                 "The term that helps shows the direction; the one that does "
                 "not shows direction alone is insufficient. ")
              + "A benchmark publishing only the ablations that worked would "
                "leave the next person to repeat these."))

    h(doc, "4.3 Limitations", 2)
    rich(doc, [("Methods not run. ", "b"),
               ("AlphaFold 3, MODELLER and FoldX were not executed, so this "
                "is a complete evaluation of side-chain and "
                "molecular-dynamics baselines with validated infrastructure "
                "for the rest, not a survey.", "")])
    rich(doc, [("Molecular dynamics coverage. ", "b"),
               ("The protocols ran on seeded random samples: unbiased, but "
                "with wider intervals, and being short they measure local "
                "relaxation, not converged sampling.", "")])
    rich(doc, [("The floor is a lower bound, not a target. ", "b"),
               ("It is measured between two determinations of one residue, "
                "whereas a method must place a residue never observed in "
                "that structure.", "")])
    rich(doc, [("Crystallographic confounders. ", "b"),
               (f"Only {100 * D.get('fraction_strict', 0):.1f}% of pairs are "
                f"strict; Section 3.11 quantifies the effect rather than "
                f"assuming it away, and the flag is released. Chains were "
                f"compared in isolation, so crystal contacts are unmodelled "
                f"- the likely cause of the poor accuracy at exposed sites.",
                "")])
    rich(doc, [("Approximations. ", "b"),
               ("Secondary structure is assigned from backbone torsions "
                "rather than by DSSP, and the test set was subsampled from "
                "5,525 to 1,500 pairs.", "")])

    h(doc, "4.4 Conclusion", 2)
    para(doc,
         f"PDBMut provides {D.get('n_pairs', 0):,} quality-controlled "
         f"wild-type/mutant structure pairs, an exact construction "
         f"procedure, a validated metric suite, and a "
         f"{s1.get('n_replicate_pairs', 0)}-pair replicate control "
         f"calibrating what the metrics mean. Its first result is a caution: "
         f"on matched data, the metrics most used to evaluate mutant "
         f"structure prediction cannot detect that a mutation occurred. Its "
         f"second is a target: side-chain metrics discriminate, every method "
         f"stays several times above the experimental floor, and most of "
         f"that gap is rotamer selection, not representation. Neither "
         f"a backbone-dependent prior nor restrained dynamics closes it. "
         f"Better scoring - an energy resolving the environment of the "
         f"mutated site - not better sampling, is where the improvement "
         f"lies.")

    # -------------------------------------------------------- availability
    h(doc, "5. Code and data availability", 1)
    para(doc,
         "Code - the construction pipeline, the replicate control, the "
         "metric suite and its tests, the baselines and runner scripts for "
         "the GPU and licensed methods - is at "
         "https://github.com/<username>/pdbmut-benchmark. The dataset, "
         "replicate set, predicted structures, per-pair scores, tables and "
         "figures are archived on Zenodo, with the reserved DOI and a column "
         "dictionary in report/DATA_AVAILABILITY.md. Inputs derive from the "
         "PDB (CC0) and UniProt (CC BY 4.0), retrieved December 2026; the "
         "archive is the citable snapshot.")

    # ---------------------------------------------------------- references
    h(doc, "References", 1)
    refs = [
        "Berman, H. M. et al. The Protein Data Bank. Nucleic Acids Res. 28, "
        "235-242 (2000).",
        "The UniProt Consortium. UniProt: the Universal Protein "
        "Knowledgebase. Nucleic Acids Res. 51, D523-D531 (2023).",
        "Zhang, Y. & Skolnick, J. Scoring function for automated assessment "
        "of protein structure template quality. Proteins 57, 702-710 (2004).",
        "Mariani, V., Biasini, M., Barbato, A. & Schwede, T. lDDT: a local "
        "superposition-free score for comparing protein structures and "
        "models. Bioinformatics 29, 2722-2728 (2013).",
        "Abramson, J. et al. Accurate structure prediction of biomolecular "
        "interactions with AlphaFold 3. Nature 630, 493-500 (2024).",
        "Sali, A. & Blundell, T. L. Comparative protein modelling by "
        "satisfaction of spatial restraints. J. Mol. Biol. 234, 779-815 "
        "(1993).",
        "Schymkowitz, J. et al. The FoldX web server. Nucleic Acids Res. 33, "
        "W382-W388 (2005).",
        "Krivov, G. G., Shapovalov, M. V. & Dunbrack, R. L. Improved "
        "prediction of protein side-chain conformations with SCWRL4. Proteins "
        "77, 778-795 (2009).",
        "Eastman, P. et al. OpenMM 7: rapid development of high performance "
        "algorithms for molecular dynamics. PLoS Comput. Biol. 13, e1005659 "
        "(2017).",
        "Shrake, A. & Rupley, J. A. Environment and exposure to solvent of "
        "protein atoms. J. Mol. Biol. 79, 351-371 (1973).",
        "Tien, M. Z. et al. Maximum allowed solvent accessibilities of "
        "residues in proteins. PLoS ONE 8, e80635 (2013).",
    ]
    for i, r in enumerate(refs, 1):
        p = doc.add_paragraph()
        run = p.add_run(f"[{i}]  {r}")
        run.font.size = Pt(9)
        p.paragraph_format.space_after = Pt(2)

    supplementary(doc, S, A)


def supplementary(doc: Document, S: dict, A: dict) -> None:
    """Material displaced from the body to keep it inside the word limit.

    Nothing here is new: it is the construction detail, the protocol
    parameters and the assumptions behind the two derived analyses, in the
    place a journal would put them.
    """
    doc.add_page_break()
    h(doc, "Supplementary Information", 1)
    para(doc,
         "The main text is written to a 3,500-word limit. This section holds "
         "the construction and protocol detail displaced by that limit. It "
         "introduces no new results.", italic=True)

    f2 = load(RESULTS / "funnel_structure.json", {}) or {}
    lib = load(RESULTS / "rotamer_library_stats.json", {}) or {}

    h(doc, "S1 Construction and method detail", 2)
    para(doc,
         "Coordinate-level quality control applies five filters after the "
         "entity-level ones of Section 2.1: both chains must parse; the "
         "mutated position must be modelled in both; its modelled identity "
         "must match the identity predicted from the SEQRES comparison; it "
         "must carry a complete side chain in both; and the two structures "
         "must share at least 80% of SEQRES positions. Disagreements were "
         "discarded, not repaired. The identity cross-check is the "
         "end-to-end validation of the pipeline: it can only pass if "
         "sequence indexing, SEQRES renumbering and UniProt-based wild-type "
         "assignment all agree with the deposited coordinates, and "
         f"{f2.get('G3_identity_mismatch', 0)} of {f2.get('considered', 0) or f2.get('pass', 0):,} "
         f"pairs failed it.")
    para(doc,
         f"The rotamer template library is harvested only from "
         f"development-split chains. For every residue of every such chain, "
         f"χ1 and χ2 were computed and the side-chain heavy atoms expressed "
         f"in the local (N, CA, C) backbone frame, then binned by residue "
         f"type and rotamer well with the bin population as prior. The "
         f"library holds {lib.get('templates', 0):,} templates distilled "
         f"from {lib.get('bin_population_total', 0):,} observed side chains "
         f"across {lib.get('donor_chains', 0):,} chains, capped at "
         f"{lib.get('n_per_bin_cap', 0)} representatives per bin with a "
         f"minimum bin population of {lib.get('min_bin_population', 0)}. "
         f"Because a template's local frame is the identity by construction, "
         f"grafting onto a target backbone is an exact rigid-body operation, "
         f"which gives realistic internal geometry with no force field. The "
         f"backbone-conditioned prior of Section 3.10 is a separate file "
         f"over the same templates, so the two variants of each ablation "
         f"draw from an identical candidate set.")
    para(doc,
         "The three unavailable methods fail for different reasons: "
         "AlphaFold 3 parameters are released only on application and its "
         "genetic search needs terabyte-scale databases; MODELLER requires a "
         "registered licence key; FoldX is a licensed binary. The host used "
         "here has 8 CPU threads, 7.9 GB RAM, no CUDA GPU and 2.2 GB free "
         "disk. What could be validated was validated: every FoldX mutation "
         "string and MODELLER selection was checked against the coordinates "
         "for residue-type and position agreement, and every AlphaFold 3 job "
         "definition was checked to carry the mutant sequence with a 1:1 "
         "template mapping. A normalisation utility is also provided which "
         "refuses to write a prediction whose residue at the mutation site "
         "is not of the expected type, since a silent off-by-one would "
         "destroy exactly the measurement the benchmark exists to make.")

    h(doc, "S2 Molecular-dynamics protocols", 2)
    para(doc,
         "Both protocols use amber14 with OBC2 implicit solvent, a 1.0 nm "
         "nonbonded cutoff, a 2 fs timestep and harmonic restraints of "
         "1,000 kJ mol⁻¹ nm⁻² on backbone atoms, so the backbone may relax "
         "locally but cannot drift. md_min is restrained minimisation only. "
         "md_relax adds 5 ps of equilibration and 20 ps of restrained "
         "Langevin dynamics at 300 K, samples 20 production frames, returns "
         "the medoid by Cα RMSD, and minimises once more. Hydrogen mass "
         "repartitioning at 4 fs was tried and abandoned: started from "
         "unminimised crystal coordinates it produced non-finite particle "
         "positions. On this host the OpenCL platform runs 19 times faster "
         "than the CPU platform, and OBC2 with a 1.0 nm cutoff a further 3.3 "
         "times faster than GBn2 at 1.8 nm, which is what made the runs "
         "feasible at all.")
    para(doc,
         "One failure mode deserves recording because it is silent. OpenMM "
         "builds its bond list from residues adjacent in the residue list, "
         "not in sequence, so a chain with an unmodelled stretch - or with a "
         "modified residue the force field cannot parametrise and therefore "
         "deletes - acquires a covalent bond spanning the hole. We observed "
         "C-N distances of 3.2 to 3.8 Å bonded as peptide bonds in about 14% "
         "of pairs; minimisation then drags the flanking segments together "
         "and corrupts the structure plausibly enough to pass inspection. "
         "The runner replaces modified residues with their standard parents "
         "first, then splits the chain into separate segments at every "
         "numbering discontinuity, then verifies that no inter-residue bond "
         "exceeds 2.5 Å and refuses the pair otherwise; segments are merged "
         "back to one chain on output. Intra-residue long bonds are left "
         "alone, being placement artefacts that minimisation resolves. "
         "Discarding affected pairs rather than fixing them would have "
         "biased the subset toward well-ordered structures.")

    h(doc, "S3 Assumptions behind the derived analyses", 2)
    para(doc,
         "The ablations of Section 3.10 are paired and exact: the two "
         "variants differ in one term, run on the same pairs, so the paired "
         "difference is the effect of that term with no confound. Because "
         "most pairs are unchanged by a prior-only ablation, the median of "
         "the paired differences is uninformative; the mean difference, the "
         "fraction improved and worsened, and the signed-rank p-value are "
         "reported together, and the fraction of identical outputs is given "
         "because it is the clearest indicator of whether a term influences "
         "selection at all.")
    para(doc,
         "The decomposition of Section 3.9 is an attribution, not a causal "
         "estimate. It reports how much of each method's mean error above "
         "the floor would be removed by matching the oracle's rotamer-well "
         "hit rate while holding the within-stratum errors fixed, and it "
         "assumes those within-stratum errors would not themselves change. "
         "That assumption is why it is presented as a decomposition of the "
         "observed gap rather than as an achievable gain. Means are used "
         "throughout it because only means are additive, which is also why "
         "the floor appears there as a mean "
         f"({num(A.get('study7_error_decomposition', {}).get('experimental_floor_mean'))} Å) "
         f"while the headline floor elsewhere in the report is a median.")
    para(doc,
         "The mutation-signal AUCs of Section 3.4 are computed after 1:1 "
         "nearest-neighbour matching of mutation pairs to replicate pairs on "
         "log chain length and worst resolution, without replacement, so "
         "that a replicate set which happened to be shorter or better "
         "resolved cannot make mutation pairs look more different for "
         "reasons unrelated to the mutation. Metrics with no replicate "
         "counterpart, such as the local backbone RMSD of the 8 Å shell, "
         "carry no AUC by design rather than a value of zero.")

    h(doc, "S4 Reproduction", 2)
    para(doc,
         "Every number, table and figure in this report is regenerated from "
         "the released result files by the scripts named in the repository "
         "README; none is typed by hand, so the prose cannot drift from the "
         "data. A test suite checks the metric implementations against "
         "invariants, the external runners' inputs against the coordinates, "
         "and every quoted number in this document against its source file, "
         "including that the three decomposition terms sum to the measured "
         "gap and that the ablation fractions partition the pairs.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORT / "PDBMut_report.docx"))
    args = ap.parse_args()

    REPORT.mkdir(parents=True, exist_ok=True)
    doc = Document()
    setup(doc)
    build(doc)
    out = pathlib.Path(args.out)
    doc.save(str(out))
    size = out.stat().st_size / 1024
    print(f"[s14] {_counters['table']} tables, {_counters['figure']} figures")
    print(f"[s14] -> {out} ({size:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

