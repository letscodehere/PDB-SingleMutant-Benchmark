# Code and data availability

## Code — GitHub

Repository: `https://github.com/<your-username>/pdbmut-benchmark`

```bash
git init
git add .
git commit -m "PDBMut: WT/mutant structure pair dataset and mutant-structure prediction benchmark"
git branch -M main
git remote add origin git@github.com:<your-username>/pdbmut-benchmark.git
git push -u origin main
git tag -a v1.0.0 -m "Release accompanying the report" && git push --tags
```

The repository contains the complete dataset-construction pipeline
(`src/s01`–`s06`), the evaluation metric suite (`src/eval/metrics.py`), its
validation tests (`tests/`), the CPU prediction baselines
(`src/methods/local_methods.py`), runner scripts for the GPU/licensed methods
(`src/methods/external/`), and the analysis that produces every table and
figure (`src/s10_analysis.py`).

`data/structures/` (~0.9 GB of trimmed chains) and
`data/interim/entry_metadata.jsonl` (~250 MB) are **not** committed; both are
regenerated exactly by `s02` and `s04`, and both are included in the Zenodo
archive. Add to `.gitignore`:

```
data/raw/
data/structures/
data/interim/entry_metadata.jsonl
data/interim/numbering.jsonl
results/predictions/
```

## Dataset and results — Zenodo

DOI: *reserve a DOI on Zenodo before submission and paste it here, together
with the concept DOI that always resolves to the latest version.*

Steps: create the deposition at <https://zenodo.org/deposit/new>, choose
*Dataset*, reserve the DOI, upload the archives below, link the GitHub
repository under *Related identifiers* (`isSupplementTo`), then publish.

### Archive contents

| File | Contents |
|---|---|
| `pdbmut_dataset_v1.tsv` | The full dataset: one row per wild-type/mutant pair with identifiers, mutation, crystallographic quality, and structural descriptors |
| `pdbmut_benchmark_test_v1.tsv` | Redundancy-capped test split used for benchmarking |
| `pdbmut_benchmark_dev_v1.tsv` | Development split (rotamer library source) |
| `pdbmut_structures_v1.tar.gz` | Trimmed single-chain PDB files, renumbered to SEQRES index |
| `pdbmut_numbering_v1.jsonl.gz` | SEQRES-index to author-numbering map for every chain, for provenance |
| `pdbmut_predictions_v1.tar.gz` | Predicted mutant structures for every benchmarked method |
| `pdbmut_scores_v1.tsv` | Per-pair, per-method, per-metric scores |
| `pdbmut_tables_v1.zip` | All result tables |
| `pdbmut_figures_v1.zip` | All nine figures, as PNG and as vector PDF |
| `pdbmut_md_predictions_v1.tar.gz` | OpenMM-relaxed mutant structures for the two molecular-dynamics protocols, with the per-pair run log |
| `pdbmut_replicate_pairs_v1.tsv` | Replicate control: pairs of independent depositions of the identical sequence of one protein, with the same metrics |
| `pdbmut_replicate_sites_v1.tsv` | Per-residue side-chain agreement at randomly chosen sites in the replicate pairs |
| `advanced_studies.json` | All eight studies: reproducibility floor, mutation-signal AUCs, confounders, backbone response, methods against the floor, the two one-term scoring-function ablations, the rotamer-selection error decomposition, and molecular-dynamics backbone motion |
| `rotamer_prior_bb.json` | Backbone-conditioned rotamer prior, p(well \| residue type, secondary structure), development split only |
| `pdbmut_backbone_motion_v1.tsv` | Per-prediction backbone motion for the molecular-dynamics protocols: motion produced, experimental change, and error after the motion |
| `PDBMut_report.docx` | The report (single-column Word; the only version) |
| `rotamer_library_v1.npz` | Side-chain template library (development split only) |
| `funnel_dataset.json`, `funnel_structure.json` | Survivor counts at every filter step |
| `summary.json` | Machine-readable version of every number quoted in the report |

### Column dictionary for `pdbmut_dataset_v1.tsv`

| Column | Meaning |
|---|---|
| `pair_id` | `<WT entry>_<chain>__<mutant entry>_<chain>` |
| `uniprot` | UniProt accession shared by both members |
| `wt_entry`, `wt_chain`, `mut_entry`, `mut_chain` | PDB entry and author chain id |
| `wt_entity`, `mut_entity` | RCSB polymer entity ids |
| `wt_aa`, `mut_aa` | One-letter wild-type and mutant residue |
| `seq_index` | 0-based index of the substitution in SEQRES |
| `uniprot_resnum` | 1-based position in the UniProt canonical sequence |
| `mutation_uniprot` | Mutation in UniProt numbering, e.g. `F47V` |
| `seq_len` | SEQRES length (identical for both members) |
| `wt_resolution`, `mut_resolution` | Resolution, Å |
| `wt_rfree`, `mut_rfree` | R-free |
| `wt_released`, `mut_released` | Initial release date |
| `wt_ligands`, `mut_ligands` | Chemical component ids of bound non-polymers |
| `ligand_match` | 1 if both members have identical ligand composition |
| `n_common`, `coverage` | Commonly modelled residues, and that count over `seq_len` |
| `ca_rmsd`, `tm_score`, `lddt_pair` | Observed wild-type vs mutant global difference |
| `local_bb_rmsd_global_frame` | Backbone RMSD of the 8 Å shell, global frame |
| `local_bb_rmsd_local_frame` | Same shell, locally re-superimposed |
| `local_allatom_rmsd_global_frame` | All shared heavy atoms of the shell |
| `cb_displacement`, `ca_displacement_site` | Movement at the mutated site |
| `rsa_wt_site` | Relative solvent accessibility of the site in the wild type, isolated chain |
| `ss_wt_site` | Approximate secondary structure (H/E/C) from backbone torsions |
| `n_neighbours_8A` | Residues within 8 Å of the site |
| `strict` | 1 if `ligand_match` and `coverage >= 0.95` |
| `split` | `dev` or `test` |
| `wt_seq`, `mut_seq` | Full SEQRES sequences |

### Provenance of inputs

| Source | Retrieved | Licence |
|---|---|---|
| wwPDB bulk SEQRES (`pdb_seqres.txt.gz`) | 2026-12-07 | CC0 |
| RCSB Data API (GraphQL), entry and entity metadata | 2026-12-07 | CC0 |
| RCSB coordinate files (mmCIF) | 2026-12-07 | CC0 |
| UniProt canonical sequences (REST `/uniprotkb/accessions`) | 2026-12-07 | CC BY 4.0 |

Because the PDB grows, re-running `s01` on a later date yields a superset. The
dataset is therefore versioned by retrieval date, and the Zenodo archive is the
citable fixed snapshot.

## Citation

> Goswami, S. *PDBMut: a benchmark of wild-type/single-site-mutant protein
> structure pairs for evaluating mutant structure prediction.* Zenodo (2026).
> doi:*<reserved DOI>*
