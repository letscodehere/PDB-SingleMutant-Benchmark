# PDBMut: a wild-type / single-site-mutant structure pair dataset, and a benchmark of mutant-structure prediction

This repository builds a dataset of experimentally determined **wild-type /
single-site-mutant protein structure pairs** from the PDB, and benchmarks
computational methods on the task: *given the wild-type structure and the
mutation, predict the mutant structure.*

Everything here is reproducible from a single command on a laptop; see
[Reproducing](#reproducing).

---

## What the dataset is

Each record pairs two X-ray structures of the same protein whose SEQRES
sequences have **identical length and differ at exactly one position**. The
wild-type member of the pair is identified by agreement with the **UniProt
canonical sequence** at that position, not by depositor annotation.

Pairs are annotated with crystallographic quality, the burial and secondary
structure of the mutated site, and the observed wild-type-to-mutant structural
difference (global and local).

## Scope and honesty statement

The dataset, the metric suite, and the eight CPU-feasible baselines in this
repository were **built and run in full** on all 1,500 test pairs. The two
OpenMM molecular-dynamics protocols were run on seeded random subsets
(`md_min` 130 pairs, `md_relax` 29 pairs) because each pair costs roughly a
thousand times more than a rotamer graft on this hardware; they are reported
with their coverage stated and compared only against the other methods
re-scored on exactly those pairs. The results for all of them in `results/`
are measured.

AlphaFold 3, MODELLER and FoldX were **not run** for the reported results:
they need a CUDA GPU and/or a licence key that the machine used for this study
does not have (8-thread CPU, 7.8 GB RAM, no GPU, ~4 GB free disk). Runner
scripts for all three are provided in
[`src/methods/external/`](src/methods/external/) and emit predictions into the
same directory layout the scorer reads, so running them on a lab host fills in
those rows with no change to the evaluation code; their inputs are validated
by `tests/test_external_runners.py` (1,500/1,500 each). **No numbers for those
three methods are reported anywhere in this repository or the report.**
Fabricated benchmark values would be worse than missing ones.

---

## Headline results

**The dataset.** 9,022 pairs across 3,647 proteins. Median wild-type-to-mutant
Cα RMSD **0.375 Å**; 85.4% of pairs differ by under 1 Å; median TM-score 0.996.

**Global metrics are uninformative for this task.** On all 1,500 held-out
pairs, every fixed-backbone method — including the do-nothing baseline — scored
Cα RMSD 0.397 Å, TM-score 0.996 and lDDT 0.962, identical to three decimals, and
tied the null baseline on **100% of pairs** for Cα RMSD, TM-score and local
backbone RMSD. Calibrated against 699 replicate pairs matched on length and
resolution, no global metric can even tell a mutation from a repeat experiment:
AUC **0.494** (Cα RMSD), **0.514** (TM-score), **0.528** (lDDT), none
significant.

**Side-chain metrics discriminate** (matched subset, n = 671):

| Method | Side-chain RMSD (Å) | χ1 within 40° |
|---|---:|---:|
| graft_modal | 1.812 | 0.481 |
| graft_bbdep *(ablation)* | 1.808 | 0.484 |
| rotamer_scan_solv *(ablation)* | 1.765 | 0.531 |
| rotamer_scan | 1.619 | 0.562 |
| rotamer_repack | 1.619 | 0.562 |
| rotamer_scan_bb *(ablation)* | 1.598 | 0.571 |
| graft_wt_chi | **1.524** | **0.629** |
| *oracle_rotamer (upper bound)* | *0.554* | *0.912* |
| md_min *(60-pair like-for-like subset)* | *1.424* | *0.550* |
| md_relax *(15-pair like-for-like subset)* | *1.434* | *0.400* |

The MD rows are scored on their own covered pairs and are not ranked against
the rest; on those pairs `graft_wt_chi` reaches 1.119 Å and 0.767 (md_min
subset) and 0.982 Å and 0.800 (md_relax subset), so the margin runs against
dynamics on both.

The best predictor of a mutant side chain's rotamer is **the rotamer of the
residue it replaced**. The oracle draws from the same 1,575 templates on the
same backbone and is 2.7× more accurate, so the bottleneck is rotamer
*selection*, not the representation.

**Where the error is.** Decomposing `graft_wt_chi`'s 1.270 Å mean gap above the
0.701 Å experimental floor: **36%** wrong rotamer well, **37%** wrong template
inside the right well, **27%** the template library's own limit — so 73% of the
recoverable error is selection, split across two scales.

**Two one-term ablations both fail.** A backbone-conditioned rotamer prior
barely changes the chosen side chain (85–89% of outputs identical, p = 0.78 and
0.84). A crude atom-level solvation term changes 88% of choices and makes the
answer significantly *worse* (+0.104 Å mean, p = 0.0045).

**Restrained MD moves the backbone the wrong way.** `md_min` displaces it
0.130 Å and `md_relax` 0.211 Å — 0.37× and 0.60× the replicate median — and
ends *further* from the mutant than the wild type already was, improving only
11.5% and 3.4% of pairs (p = 8.4 × 10⁻²⁰, 7.5 × 10⁻⁹), while still scoring
TM-score > 0.99.

See [`report/PDBMut_report.docx`](report/PDBMut_report.docx) for the full
write-up — a single-column Word document with every table and figure, built by
`s14` from the result files. It is the **only** report: the earlier two-column
LaTeX/PDF version was removed, because it predated the molecular-dynamics runs,
the two scoring-function ablations and the error decomposition, and a
superseded copy of a report is worse than none.

No number in the report is typed by hand: every one regenerates from the result
files, so the prose cannot drift from the released data. Cross-references are
generated too — tables are addressed by label, and the builder fails loudly if
a section is added, moved or removed in a way that would renumber them.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| 1 | `s01_find_candidate_pairs.py` | Download the wwPDB bulk SEQRES file; find *all* Hamming-distance-1 protein chain pairs |
| 2 | `s02_fetch_entry_metadata.py` | Pull experimental metadata for every entry involved (RCSB GraphQL) |
| 3 | `s03_build_pairs.py` | Quality filters; assign wild type vs mutant by UniProt alignment |
| 4 | `s04_fetch_structures.py` | Download mmCIFs, extract the single chain, renumber to SEQRES index |
| 5 | `s05_annotate_pairs.py` | Coordinate-level QC; annotate structural descriptors |
| 6 | `s06_define_dataset.py` | De-duplicate mutations, cap per protein, grouped dev/test split |
| 7 | `s07_build_rotamer_library.py` | Harvest side-chain templates from **dev-split** chains only |
| 8 | `s08_run_predictions.py` | Run the CPU methods, write predictions |
| 9 | `s09_evaluate.py` | Score any method's predictions against the experimental mutant |
| 10 | `s10_analysis.py` | Tables, statistics, figures |
| 12 | `s12_replicate_control.py` | Build the replicate control: pairs of independent depositions of the *identical* sequence of one protein |
| 13 | `s13_advanced_analysis.py` | Eight studies: reproducibility floor, mutation-signal AUC, confounders, backbone response, methods vs floor, scoring-function ablations, error decomposition, MD backbone motion |
| 14 | `s14_build_docx.py` | Build the single-column Word report (the deliverable) |

Stage 11 built the superseded LaTeX/PDF report and was removed with it; the
remaining stage numbers match their file names rather than closing the gap.

### Step 1 is exact, not heuristic

Finding single-substitution pairs by brute force over ~1.2 M chains means
~7 x 10^11 comparisons. Instead, note that **two equal-length sequences
differing at exactly one position must share either their first half or their
second half exactly.** Indexing every sequence under both half-keys therefore
guarantees that any Hamming-1 pair collides in at least one bucket. The filter
is *complete* (no false negatives), and reduces the work to a few hundred
thousand in-bucket comparisons.

### Why residues are renumbered to SEQRES index

Stage 4 renames every extracted chain to `A` and renumbers residues to their
mmCIF `label_seq_id`. Because a pair's two SEQRES are the same length and differ
at one position, **residue *i* of the wild type corresponds to residue *i* of
the mutant by construction**. No alignment happens at evaluation time, which
removes a common and silent source of benchmarking error. Author numbering is
preserved in `data/interim/numbering.jsonl`.

---

## Three design decisions that drive the conclusions

**1. A null baseline is mandatory.** A point mutant is globally almost identical
to its wild type. Any method can score a near-perfect TM-score by *returning the
wild-type structure unchanged*. The `null_wt` method does exactly that, and
every other method is reported relative to it. Global metrics alone cannot
distinguish mutant-structure prediction methods, and reporting them alone would
be misleading.

**2. Redundancy must be controlled, or the benchmark measures lysozyme.** A few
proteins (staphylococcal nuclease, SARS-CoV-2 Mpro, beta-lactamase, T4 lysozyme)
contribute hundreds of mutants each. The benchmark set keeps at most 10 pairs
per protein, chosen to diversify substitution type and burial, and results are
additionally reported as **per-protein medians**.

**3. The dev/test split is grouped by protein.** The rotamer library is
harvested only from development-split chains, so no protein donates side chains
that are later used to predict it. A pair-level random split would leak.

---

## Metric panel

Local metrics are computed in the frame set by the **global** CA superposition.
A prediction that places a side chain correctly relative to a locally
re-superimposed neighbourhood, while displacing the whole region, is not a
correct mutant structure.

| Scope | Metric |
|---|---|
| Global | CA-RMSD, TM-score, all-heavy-atom lDDT |
| 8 Å shell | backbone RMSD, all-atom RMSD |
| Mutated residue | symmetry-aware side-chain RMSD, chi1 error, chi1 within 40°, chi2 error, CB error |

Side-chain RMSD minimises over chemically equivalent atom swaps
(Asp/Glu/Phe/Tyr/Arg); chi2 is folded to 180° for symmetric residues. lDDT uses
a KD-tree neighbour list, so it runs in linear memory.

The metric implementations are validated against invariants in
`tests/test_metrics.py`: self-comparison gives RMSD 0 / TM-score 1 / lDDT 1,
scores are invariant to rigid-body motion, and `d0(100) = 3.65 Å` reproduces
the published Zhang–Skolnick value.

---

## Reproducing

### Methods in the benchmark

| Method | What it does |
|---|---|
| `null_wt` | Return the wild type unchanged — the mandatory control |
| `graft_modal` | Graft the most populated rotamer of the target type |
| `graft_bbdep` | Graft the most likely rotamer **given the backbone state** of the site |
| `graft_wt_chi` | Graft the template closest in χ to the residue being replaced |
| `rotamer_scan` | Soft-sphere repulsion + rotamer prior over all templates |
| `rotamer_scan_bb` | As above, prior conditioned on the backbone state |
| `rotamer_scan_solv` | As `rotamer_scan`, plus an atom-level solvation term |
| `rotamer_repack` | `rotamer_scan`, then iterative re-selection of neighbours |
| `md_min` | Restrained minimisation, amber14 + OBC2 (subset) |
| `md_relax` | Minimisation, 5 ps equilibration, 20 ps restrained MD, medoid frame (subset) |
| *`oracle_rotamer`* | *Diagnostic upper bound; uses the answer, never reported as a prediction* |

`graft_bbdep`/`rotamer_scan_bb` and `rotamer_scan_solv` exist as **paired
one-term ablations**: each differs from its baseline in exactly one term of
the scoring function, so the paired difference measures that term and nothing
else.

```bash
pip install -r requirements.txt
python src/s01_find_candidate_pairs.py      # ~70 MB download
python src/s02_fetch_entry_metadata.py      # ~2 min
python src/s03_build_pairs.py
python src/s04_fetch_structures.py          # ~70 min, streams and discards mmCIFs
python src/s05_annotate_pairs.py --serial   # ~80 min
python src/s06_define_dataset.py --max-test-pairs 1500
python src/s07_build_rotamer_library.py
python src/s08_run_predictions.py --workers 1 --with-oracles   # all 8 CPU methods + oracle
python src/s09_evaluate.py --workers 1
python src/s10_analysis.py

# replicate control and the studies that depend on it
python src/s12_replicate_control.py all
python src/s13_advanced_analysis.py

# molecular dynamics (OpenMM; resumable, seeded random order).
# Run these BEFORE s09/s10/s13 if the MD rows are wanted in the results;
# re-run s09 afterwards to score them.
python src/methods/external/run_md_openmm.py --protocol md_min   --sample 300
python src/methods/external/run_md_openmm.py --protocol md_relax --sample 150

# the report
python src/s14_build_docx.py            # the single-column Word deliverable

# tests
python tests/test_metrics.py                # 21 invariant checks
python tests/test_external_runners.py       # 10 input-validation checks
python tests/test_report_numbers.py         # 136 report-vs-data checks
```

Stage 4 deletes each mmCIF immediately after extracting its chain, so peak disk
use stays a few MB regardless of dataset size; the retained single-chain files
total under 1 GB.

### A note on parallelism

Stages 5, 8 and 9 accept `--workers`, but on a host with little free RAM
**`--serial` is both safer and faster**. Measured here (0.8 GB free, other
applications running): two worker processes managed 1.4 pairs/s and were
repeatedly killed by the OS, while serial execution ran at 2.8 pairs/s and
never failed. Worker processes hard-killed for memory either raise
`BrokenProcessPool` or wedge the parent waiting on `map()`.

Stage 5 is resumable — it streams results to JSON Lines and skips completed
pairs on a re-run. For an unattended run on an unreliable host:

```bash
python src/util_supervise.py \
    --progress-file data/interim/pairs_annotated.jsonl \
    -- python -I -u src/s05_annotate_pairs.py --serial
```

The supervisor restarts the stage until it succeeds, giving up only if an
attempt makes no progress at all.

### Adding a method

Write predictions as `results/predictions/<method>/<pair_id>.pdb.gz`, one chain,
residues numbered by SEQRES index, then re-run `s09_evaluate.py`. For a tool
with its own numbering, pipe its output through
`src/methods/external/normalize_prediction.py`, which aligns, renumbers, and
**refuses to write the file** if the residue landing on the mutation site is not
the expected type — a silent off-by-one would otherwise destroy exactly the
measurement the benchmark exists to make.

---

## Layout

```
data/
  dataset_pairs.tsv        full released dataset, one row per pair
  benchmark_test.tsv       redundancy-capped test split
  benchmark_dev.tsv        development split
  rotamer_library.npz      side-chain templates (dev split only)
  structures/              trimmed single chains, SEQRES-numbered
  interim/                 caches and provenance
results/
  per_pair_scores.tsv      every method x pair x metric
  tables/                  dataset and benchmark tables
  figures/                 figures 1-9
  funnel_*.json            filter survivor counts
src/                       pipeline (see table above)
report/
  PDBMut_report.docx       the report (single column, built by s14)
  figures/                 vector copies of figures 1-9
  DATA_AVAILABILITY.md     Zenodo archive contents
tests/                     metric validation
```

## Data and code availability

- Code: this repository.
- Dataset, predictions and benchmark results: archived on Zenodo.

See [`report/DATA_AVAILABILITY.md`](report/DATA_AVAILABILITY.md) for the exact
contents of the archive and the deposition steps.

## Licence

Code under MIT. Coordinate data derive from the PDB (CC0) and sequence
annotation from UniProt (CC BY 4.0).
