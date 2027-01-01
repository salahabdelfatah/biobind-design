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

---

## Verified Benchmark Results

Every metric below is taken directly from each live Google Colab GPU run's exported `summary/*_candidates.csv` and `biobind_dock_handoff/handoff_manifest.json`. Zero unknown residues (`X`) and zero unpaired cysteines (`C`) were emitted across all `83` unique designed sequences (`27 + 28 + 28`).

### `PDB 1YCR` — MDM2–p53 Helical Peptide Redesign (`ProteinMPNN` + `ESM-2` PLL)

- **Resolved binder:** `ETFSDLWKLLPEN` (13 aa, author `17–29`). The buried triad `Phe19 (3)`, `Trp23 (7)`, `Leu26 (10)` was **held fixed** by `fixed_positions_1based: [3, 7, 10]`, so its conservation across all `27` designs is a constraint, not a result; the remaining `10` positions were free.
- **Triage & handoff:** **`27 / 27`** pass triage; `6` on Pareto Tier 1; **`5`** diverse Tier-1 binders exported (achieved minimum pairwise divergence `0.154`; gate `≥15%`) with schema-valid `biobind-dock` + standalone `Boltz-2` `version: 1` YAMLs.

| Rank | Candidate | Sequence | `MPNN` ↓ | `ESM-2 PLL` ↑ | `⟨μH⟩ (100°)` | Salt Bridges | Liabilities | Mut. vs WT |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `proteinmpnn_039` | `ETFEELWKRLPQS` | `1.301` | `-2.719` | `0.625` | `3` | `0` | `5` |
| **2** | `proteinmpnn_043` | `ETFEELWNKLPKS` | `1.228` | `-2.636` | `0.593` | `1` | `0` | `6` |
| **4** | `proteinmpnn_020` | `ETFEELWSKLPSS` | `1.150` | `-2.657` | `0.456` | `1` | `0` | `6` |
| **5** | `proteinmpnn_047` | `MTFEELWSKLPDS` | `1.250` | `-2.560` | `0.413` | `2` | `1 (Met)` | `7` |
| **6** | `proteinmpnn_008` | `MTFEEIWSKLPQS` | `1.159` | `-2.633` | `0.420` | `1` | `1 (Met)` | `8` |

### `PDB 9F6S` — PDLIM5 PDZ–AAK1 Post-Cutoff Peptide Design (`ProteinMPNN` + `ESM-2` PLL)

- **Resolved binder:** `DQLIDL` (6 aa, author `956–961`). The C-terminal `P0` anchor `Leu961 (6)` was **held fixed** by `fixed_positions_1based: [6]`, so its conservation is a constraint, not a result; the other `5` positions were free.
- **Convergence at the free positions:** **`26 / 28`** designs retain a hydrophobic `V`/`I` at `P-2`, recovering wild-type `Ile959` — a genuine recovery at a pocket anchor the model was free to change. Separately, **`28 / 28`** place `W` at `P-1`, **replacing** wild-type `Asp960`, whose `OD2` sits `2.93 Å` from `Arg17 NH1` in the deposited structure. That substitution abolishes a specific polar contact and is **untested** — no co-folding or MD has been run on these designs. Note also that PDLIM5 is reported to bind with only the `P0` residue in the groove ([Elkins *et al.* 2010](https://doi.org/10.1002/pro.349)), so the canonical class I / class II framing does not straightforwardly apply here.
- **Triage & handoff:** **`18 / 28`** pass triage (`10` filtered for `gravy_out_of_range`, `hydrophobic_patch_4`, or low `⟨μH⟩`); **`5`** diverse Tier-1 binders exported (achieved minimum pairwise divergence `0.333`; gate `≥25%`).

| Rank | Candidate | Sequence | `MPNN` ↓ | `ESM-2 PLL` ↑ | `⟨μH⟩ (160°)` | β-Propensity | Liabilities | Mut. vs WT |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `proteinmpnn_021` | `MEEIWL` | `1.527` | `-2.483` | `0.285` | `0.502` | `1 (Met)` | `4` |
| **2** | `proteinmpnn_001` | `MEKVWL` | `1.647` | `-2.444` | `0.316` | `0.548` | `1 (Met)` | `5` |
| **3** | `proteinmpnn_045` | `DAEVWL` | `1.884` | `-3.306` | `0.489` | `0.500` | `0` | `4` |
| **5** | `proteinmpnn_026` | `SSKVWL` | `1.735` | `-3.153` | `0.416` | `0.562` | `0` | `5` |
| **8** | `proteinmpnn_027` | `SEDIWL` | `1.506` | `-3.329` | `0.308` | `0.483` | `0` | `4` |

### De Novo Group-3 LEA 22-mer Amphipathic Helix (`Motif MCMC` + `ESM-2` PLL)

- **Motif:** `TAQAAKEKAXETAQAAKEKAXE` (22 aa, positions `10` & `21` designed; `max_gravy: -0.2`, `max_liabilities: 0`).
- **Triage & handoff:** **`28 / 28`** pass triage, **`28 / 28`** classified **IDP / LEA** (above Uversky boundary), **`0`** chemical/aggregation liabilities, and all `GRAVY ≤ -1.07`. Because the job is target-free, the handoff cleanly writes `designed_candidates.fasta` and sets `biobind_dock_yaml: null` in `handoff_manifest.json`.

| Rank | Candidate | Sequence | `ESM-2 PLL` ↑ | Perplexity ↓ | `⟨μH⟩₁₁` | Uversky Gap | `AEKQ` | Salt Bridges | Tier |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `motif_mcmc_004` | `TAQAAKEKARETAQAAKEKARE` | `-0.258` | `1.29` | `0.462` | `+0.110` | `0.818` | `4` | `1` |
| **2** | `motif_mcmc_001` | `TAQAAKEKARETAQAAKEKAKE` | `-0.653` | `1.92` | `0.462` | `+0.107` | `0.864` | `4` | `1` |
| **3** | `motif_mcmc_007` | `TAQAAKEKAKETAQAAKEKAKE` | `-0.305` | `1.36` | `0.393` | `+0.104` | `0.909` | `4` | `2` |
| **4** | `motif_mcmc_003` | `TAQAAKEKAKETAQAAKEKARE` | `-0.576` | `1.78` | `0.443` | `+0.107` | `0.864` | `4` | `2` |
| **5** | `motif_mcmc_005` | `TAQAAKEKARETAQAAKEKAQE` | `-0.730` | `2.07` | `0.462` | `+0.088` | `0.864` | `3` | `3` |

### Diagnostic Figures

| | `1YCR` (MDM2–p53) | `9F6S` (PDLIM5 PDZ–AAK1) | `LEA 22-mer` (De Novo Helix) |
| :--- | :--- | :--- | :--- |
| **Helical / β-Wheel** | ![](docs/figures/1YCR/1YCR_MDM2_Helix_Design_helical_wheel.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_PDZ_Design_helical_wheel.png) | ![](docs/figures/LEA_22mer/LEA_Group3_Amphipathic_22mer_helical_wheel.png) |
| **Pareto Landscape** | ![](docs/figures/1YCR/1YCR_MDM2_Helix_Design_pareto_landscape.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_PDZ_Design_pareto_landscape.png) | ![](docs/figures/LEA_22mer/LEA_Group3_Amphipathic_22mer_pareto_landscape.png) |
| **Conservation Profile** | ![](docs/figures/1YCR/1YCR_MDM2_Helix_Design_sequence_conservation.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_PDZ_Design_sequence_conservation.png) | ![](docs/figures/LEA_22mer/LEA_Group3_Amphipathic_22mer_sequence_conservation.png) |
| **Uversky CH Diagram** | ![](docs/figures/1YCR/1YCR_MDM2_Helix_Design_uversky_phase.png) | ![](docs/figures/9F6S/9F6S_PDLIM5_PDZ_Design_uversky_phase.png) | ![](docs/figures/LEA_22mer/LEA_Group3_Amphipathic_22mer_uversky_phase.png) |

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
