# `biobind-design`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/salahabdelfatah/biobind-design/actions/workflows/ci.yml/badge.svg)](https://github.com/salahabdelfatah/biobind-design/actions/workflows/ci.yml)

Target-conditioned **AI Peptide & Amphipathic Helix Design** toolkit (**`ProteinMPNN`**, **`ESM-2`**, optional **`RFdiffusion`**) featuring **first-principles biophysical, Uversky IDP, and developability triage**, **Pareto diversity selection**, **300-DPI diagnostic figures**, and **1-command handoff into [`biobind-dock`](https://github.com/salahabdelfatah/biobind-dock) → [`biobind-md`](https://github.com/salahabdelfatah/biobind-md)**.

---

## Closed-Loop Suite Architecture

```mermaid
flowchart LR
    A[Target PDB / Motif / LEA Repeat] --> B["biobind-design<br/>ProteinMPNN / ESM-2 / RFdiffusion"]
    B --> C["Biophysics & Developability Triage<br/>μH · Helicity · Uversky CH · Liabilities"]
    C --> D["Pareto Front & Diversity Picker<br/>Top-K FASTA + YAMLs"]
    D --> E["biobind-dock<br/>Boltz-2 / Chai-1 + UniProt Site Gate"]
    E --> F["biobind-md<br/>20 ns GPU MD · MM/GBSA · Hotspots"]
```

---

## Design Engines & Biophysical Triage

| Component | What It Computes / Runs |
| :--- | :--- |
| **`ProteinMPNN` wrapper** (`engines.py`) | Pure-Python JSONL builders (`parsed_pdbs.jsonl`, `assigned_pdbs.jsonl`, `fixed_pdbs.jsonl`) — preserves buried 3D pocket anchors while redesigning flanking/rim residues |
| **`ESM-2` PLL scorer & MCMC** (`engines.py`) | Chunked batched masked pseudo-log-likelihood (`esm2_pll_mean`, pseudo-perplexity) for fast T4 GPU evolutionary plausibility scoring |
| **Amphipathic / LEA MCMC** (`engines.py`) | Zero-GPU pure-NumPy simulated annealing optimizing dual 11-mer `⟨μH⟩` (`100°`), Uversky IDP solubility, `AEKQ` enrichment, and `(i, i+3)/(i, i+4)` E/K salt bridges |
| **Optional `RFdiffusion`** (`engines.py`) | Reproducible hotspot-conditioned de novo backbone generator feeding straight into `ProteinMPNN` |
| **Biophysics & Developability** (`biophysics.py`) | Henderson–Hasselbalch net charge / `pI`, Kyte–Doolittle `GRAVY`, Eisenberg `⟨μH⟩`, Pace–Scholtz helicity, Uversky CH disorder gap, and chemical/aggregation liability flags (`Cys`, `Met`, `NG/NS`, `DG/DP`, 4-mer hydrophobic patches, homopolymers) |
| **Pareto & Diversity Triage** (`triage.py`) | Non-dominated Pareto peeling across `(AI fitness, biophysical score, -liabilities)` + novelty gate vs. WT + greedy pairwise sequence divergence |
| **1-Command Handoff** (`handoff.py`) | Exports `designed_candidates.fasta`, schema-valid `biobind-dock` YAML configs, and standalone `Boltz-2` `version: 1` YAMLs |

---

## One-Click Colab Workflows & Public Benchmarks

| Workflow | Engine Stack | Target / Motif | Colab Launcher |
| :--- | :--- | :--- | :--- |
| **Helical Peptide Redesign** | `ProteinMPNN` + `ESM-2` PLL + Triage | `PDB 1YCR` (MDM2–p53; fixes `Phe19, Trp23, Leu26`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-design/blob/main/notebooks/workflow_peptide_redesign_1YCR_MDM2.ipynb) |
| **Post-Cutoff PDZ Design** | `ProteinMPNN` + `ESM-2` PLL + Triage | `PDB 9F6S` (PDLIM5 PDZ–AAK1; fixes `P0 Leu`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-design/blob/main/notebooks/workflow_pdz_peptide_design_9F6S.ipynb) |
| **Amphipathic / LEA Helix Designer** | Motif MCMC + `ESM-2` PLL + Uversky CH | De novo 22-aa Group-3 LEA protective repeat | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-design/blob/main/notebooks/workflow_amphipathic_lea_helix_designer.ipynb) |
| **Optional De Novo Backbones** | `RFdiffusion` → `ProteinMPNN` → `ESM-2` | `PDB 1YCR` MDM2 hotspots (`A54, A58, A61, A93`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-design/blob/main/notebooks/workflow_optional_rfdiffusion_backbone_1YCR.ipynb) |

> Live Colab benchmark tables and 300-DPI figures (`helical_wheel`, `pareto_landscape`, `sequence_conservation`, `uversky_phase`) will be added here directly from each notebook's exported CSV/JSON run bundles.

---

## Quickstart

### Local Installation & Offline Test Suite

```bash
git clone https://github.com/salahabdelfatah/biobind-design.git
cd biobind-design
pip install -e ".[dev]"
pytest -v
```

### CLI Commands

```bash
# Validate a design job YAML
biobind-design validate-config configs/benchmark_1ycr_mdm2_peptide.yaml

# Profile any peptide sequence + save helical wheel PNG
biobind-design profile-sequence --seq TAQAAKEKAAETAQAAKEKAAE --mode disordered_lea --out work/profile

# Inspect 3D receptor-binder contacts & suggest fixed pocket-anchor positions
biobind-design inspect-interface --pdb 1YCR --receptor A --binder B --out work/1ycr_iface

# Run fast offline LEA amphipathic motif design + triage + 4 figures + biobind-dock handoff
biobind-design design-motif configs/motif_lea_amphipathic_helix.yaml --out work/lea_22mer
```

---

## Companion Repositories

1. **[`salahabdelfatah/biobind-dock`](https://github.com/salahabdelfatah/biobind-dock)** — Validates designed peptides via blind **`Boltz-2`** / **`Chai-1`** co-folding, exact **`DockQ`**, and live **UniProtKB** functional-site alignment.
2. **[`salahabdelfatah/biobind-md`](https://github.com/salahabdelfatah/biobind-md)** — Tests top docked complexes with **`20 ns` GPU GROMACS MD**, KDE 2D FEL, `DCCM`, `ProLIF`, and block-bootstrapped **MM/GBSA** hotspot decomposition.

## License

Released under the [MIT License](LICENSE).
