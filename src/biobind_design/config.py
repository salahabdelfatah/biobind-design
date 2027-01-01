"""Typed YAML configuration schema and validation for biobind-design."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

VALID_ENGINES = {"proteinmpnn", "esm2_mcmc", "motif_mcmc", "rfdiffusion_mpnn"}
VALID_SECONDARY_MODES = {"alpha_helix", "beta_strand", "linear_loop", "disordered_lea"}
VALID_DOCK_ENGINES = {"boltz2", "chai1"}
VALID_DOCK_POCKET_MODES = {"blind_cofold", "hotspot_residues"}
STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
_STANDARD_AA_SET = set(STANDARD_AA)


@dataclass
class TriageConfig:
    """Biophysical, developability, novelty, and diversity triage gates."""

    ph: float = 7.4
    min_net_charge: float = -6.0
    max_net_charge: float = 6.0
    min_gravy: float = -2.5
    max_gravy: float = 0.8
    min_mu_h: float = 0.15
    max_liabilities: int = 1
    disallow_cysteine: bool = True
    min_mutations_vs_wt: int = 2
    max_identity_vs_wt: float = 0.88
    min_pairwise_divergence: float = 0.15
    top_k_export: int = 5


@dataclass
class HandoffDockConfig:
    """Configuration for 1-command export into biobind-dock (and downstream biobind-md)."""

    dock_engine: str = "boltz2"
    pocket_mode: str = "blind_cofold"
    num_dock_poses: int = 5
    validate_uniprot: bool = True
    md_production_ns: float = 20.0


@dataclass
class DesignJobConfig:
    """Complete target-conditioned peptide or amphipathic-helix design job specification."""

    job_name: str
    engine: str = "proteinmpnn"
    secondary_mode: str = "alpha_helix"
    pdb_id: str | None = None
    uniprot_id: str | None = None
    receptor_pdb: str | None = None
    receptor_chains: list[str] = field(default_factory=lambda: ["A"])
    binder_chain: str = "B"
    seed_sequence: str | None = None
    binder_length: int = 14
    fixed_positions_1based: list[int] = field(default_factory=list)
    motif_pattern: str | None = None
    hotspot_residues: list[str] = field(default_factory=list)
    num_candidates: int = 48
    sampling_temps: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3])
    esm2_model_name: str = "facebook/esm2_t12_35M_UR50D"
    mcmc_steps: int = 250
    seed: int = 202701
    triage: TriageConfig = field(default_factory=TriageConfig)
    handoff: HandoffDockConfig = field(default_factory=HandoffDockConfig)

    def resolved_seed_and_fixed(self) -> tuple[str | None, list[int]]:
        """Return uppercase seed sequence and deduplicated sorted 1-based fixed positions."""
        fixed = {int(p) for p in self.fixed_positions_1based}
        seq = self.seed_sequence.strip().upper() if self.seed_sequence else None
        if self.motif_pattern:
            pat = self.motif_pattern.strip().upper()
            eff_len = len(pat)
            if seq is not None:
                if len(seq) != eff_len:
                    raise ValueError(
                        f"motif_pattern length ({eff_len}) must match seed_sequence length ({len(seq)})."
                    )
                for idx, (s_ch, p_ch) in enumerate(zip(seq, pat), start=1):
                    if p_ch != "X":
                        if s_ch != p_ch:
                            raise ValueError(
                                f"motif_pattern conflicts with seed_sequence at position {idx}: "
                                f"motif={p_ch!r}, seed={s_ch!r}."
                            )
                        fixed.add(idx)
            else:
                for idx, ch in enumerate(pat, start=1):
                    if ch != "X":
                        fixed.add(idx)
        elif seq is not None:
            eff_len = len(seq)
        else:
            eff_len = self.binder_length

        for pos in sorted(fixed):
            if not (1 <= pos <= eff_len):
                raise ValueError(
                    f"fixed_positions_1based entry {pos} is out of range [1, {eff_len}]."
                )
        return seq, sorted(fixed)

    def validate(self) -> list[str]:
        """Validate configuration strictly; return non-fatal advisory warnings."""
        warnings: list[str] = []

        if not self.job_name or not re.fullmatch(r"[A-Za-z0-9._-]+", self.job_name):
            raise ValueError(
                f"job_name={self.job_name!r} must be non-empty and filesystem-safe "
                "(alphanumeric, ., _, -)."
            )
        if self.engine not in VALID_ENGINES:
            raise ValueError(
                f"Unsupported engine={self.engine!r}; choose from {sorted(VALID_ENGINES)}."
            )
        if self.secondary_mode not in VALID_SECONDARY_MODES:
            raise ValueError(
                f"Unsupported secondary_mode={self.secondary_mode!r}; "
                f"choose from {sorted(VALID_SECONDARY_MODES)}."
            )
        if not self.receptor_chains:
            raise ValueError("receptor_chains must contain at least one chain identifier.")
        if self.binder_chain in set(self.receptor_chains):
            raise ValueError(
                f"binder_chain={self.binder_chain!r} must not overlap receptor_chains={self.receptor_chains!r}."
            )

        if self.binder_length < 3:
            raise ValueError("binder_length must be >= 3.")

        if self.seed_sequence is not None:
            seq = self.seed_sequence.strip().upper()
            if not seq or not set(seq).issubset(_STANDARD_AA_SET):
                bad = sorted(set(seq) - _STANDARD_AA_SET)
                raise ValueError(
                    f"seed_sequence contains non-standard residues {bad!r}; allowed: {STANDARD_AA}."
                )
            eff_len = len(seq)
        else:
            eff_len = self.binder_length

        if self.motif_pattern is not None:
            pat = self.motif_pattern.strip().upper()
            allowed = _STANDARD_AA_SET | {"X"}
            if not pat or not set(pat).issubset(allowed):
                bad = sorted(set(pat) - allowed)
                raise ValueError(
                    f"motif_pattern contains invalid characters {bad!r}; allowed: standard AA or 'X'."
                )
            if self.seed_sequence is not None:
                seed_up = self.seed_sequence.strip().upper()
                if len(pat) != len(seed_up):
                    raise ValueError(
                        f"motif_pattern length ({len(pat)}) must match seed_sequence length ({len(seed_up)})."
                    )
                for idx, (s_ch, p_ch) in enumerate(zip(seed_up, pat), start=1):
                    if p_ch != "X" and s_ch != p_ch:
                        raise ValueError(
                            f"motif_pattern conflicts with seed_sequence at position {idx}: "
                            f"motif={p_ch!r}, seed={s_ch!r}."
                        )
            eff_len = len(pat)

        if self.engine == "motif_mcmc" and self.secondary_mode == "beta_strand" and eff_len < 7:
            warnings.append(
                f"engine='motif_mcmc' with secondary_mode='beta_strand' and length={eff_len} (<7): "
                "hydrophobic moment <muH> is noisy for very short strands."
            )

        for pos in self.fixed_positions_1based:
            if not (1 <= int(pos) <= eff_len):
                raise ValueError(
                    f"fixed_positions_1based entry {pos} is out of range [1, {eff_len}]."
                )

        if self.engine in {"proteinmpnn", "rfdiffusion_mpnn"} and not (self.pdb_id or self.receptor_pdb):
            raise ValueError(
                f"engine={self.engine!r} requires either pdb_id or receptor_pdb."
            )
        if self.engine == "esm2_mcmc" and self.seed_sequence is None and self.motif_pattern is None:
            warnings.append(
                "engine='esm2_mcmc' has no seed_sequence/motif_pattern; a random amphipathic seed will be used."
            )

        if self.num_candidates < 1:
            raise ValueError("num_candidates must be >= 1.")
        if self.mcmc_steps < 1:
            raise ValueError("mcmc_steps must be >= 1.")
        if not self.sampling_temps or any(float(t) <= 0 for t in self.sampling_temps):
            raise ValueError("sampling_temps must be a non-empty list of positive floats.")

        tr = self.triage
        if not (0.0 <= tr.ph <= 14.0):
            raise ValueError("triage.ph must lie within [0.0, 14.0].")
        if tr.min_net_charge > tr.max_net_charge:
            raise ValueError("triage.min_net_charge must be <= triage.max_net_charge.")
        if tr.min_gravy > tr.max_gravy:
            raise ValueError("triage.min_gravy must be <= triage.max_gravy.")
        if tr.min_mu_h < 0.0:
            raise ValueError("triage.min_mu_h must be >= 0.0.")
        if tr.max_liabilities < 0:
            raise ValueError("triage.max_liabilities must be >= 0.")
        if tr.min_mutations_vs_wt < 0:
            raise ValueError("triage.min_mutations_vs_wt must be >= 0.")
        if not (0.0 <= tr.max_identity_vs_wt <= 1.0):
            raise ValueError("triage.max_identity_vs_wt must lie within [0.0, 1.0].")
        if not (0.0 <= tr.min_pairwise_divergence <= 1.0):
            raise ValueError("triage.min_pairwise_divergence must lie within [0.0, 1.0].")
        if tr.top_k_export < 1:
            raise ValueError("triage.top_k_export must be >= 1.")

        hd = self.handoff
        if hd.dock_engine not in VALID_DOCK_ENGINES:
            raise ValueError(
                f"Unsupported handoff.dock_engine={hd.dock_engine!r}; "
                f"choose from {sorted(VALID_DOCK_ENGINES)}."
            )
        if hd.pocket_mode not in VALID_DOCK_POCKET_MODES:
            raise ValueError(
                f"Unsupported handoff.pocket_mode={hd.pocket_mode!r}; "
                f"choose from {sorted(VALID_DOCK_POCKET_MODES)}."
            )
        if hd.pocket_mode == "hotspot_residues":
            if not self.hotspot_residues:
                raise ValueError(
                    "handoff.pocket_mode='hotspot_residues' requires a non-empty hotspot_residues list."
                )
            for hs in self.hotspot_residues:
                if not re.fullmatch(r"[A-Za-z0-9]+:-?\d+[A-Za-z]?", str(hs).strip()):
                    raise ValueError(
                        f"Invalid hotspot_residues entry {hs!r}; expected format 'CHAIN:RESNUM' (e.g. 'A:54')."
                    )
        if hd.num_dock_poses < 1:
            raise ValueError("handoff.num_dock_poses must be >= 1.")
        if hd.md_production_ns <= 0:
            raise ValueError("handoff.md_production_ns must be > 0.")

        return warnings


def load_design_config(path: str | Path) -> DesignJobConfig:
    """Load and strictly validate a DesignJobConfig from a YAML file."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML configuration must be a mapping: {cfg_path}")

    t_raw = data.get("triage") or {}
    triage = TriageConfig(
        ph=float(t_raw.get("ph", 7.4)),
        min_net_charge=float(t_raw.get("min_net_charge", -6.0)),
        max_net_charge=float(t_raw.get("max_net_charge", 6.0)),
        min_gravy=float(t_raw.get("min_gravy", -2.5)),
        max_gravy=float(t_raw.get("max_gravy", 0.8)),
        min_mu_h=float(t_raw.get("min_mu_h", 0.15)),
        max_liabilities=int(t_raw.get("max_liabilities", 1)),
        disallow_cysteine=bool(t_raw.get("disallow_cysteine", True)),
        min_mutations_vs_wt=int(t_raw.get("min_mutations_vs_wt", 2)),
        max_identity_vs_wt=float(t_raw.get("max_identity_vs_wt", 0.88)),
        min_pairwise_divergence=float(t_raw.get("min_pairwise_divergence", 0.15)),
        top_k_export=int(t_raw.get("top_k_export", 5)),
    )

    h_raw = data.get("handoff") or {}
    handoff = HandoffDockConfig(
        dock_engine=str(h_raw.get("dock_engine", "boltz2")),
        pocket_mode=str(h_raw.get("pocket_mode", "blind_cofold")),
        num_dock_poses=int(h_raw.get("num_dock_poses", 5)),
        validate_uniprot=bool(h_raw.get("validate_uniprot", True)),
        md_production_ns=float(h_raw.get("md_production_ns", 20.0)),
    )

    seed_raw = data.get("seed_sequence")
    motif_raw = data.get("motif_pattern")
    binder_len = int(data.get("binder_length", len(str(seed_raw).strip()) if seed_raw else (len(str(motif_raw).strip()) if motif_raw else 14)))

    cfg = DesignJobConfig(
        job_name=str(data.get("job_name", "")),
        engine=str(data.get("engine", "proteinmpnn")),
        secondary_mode=str(data.get("secondary_mode", "alpha_helix")),
        pdb_id=str(data["pdb_id"]).upper() if data.get("pdb_id") else None,
        uniprot_id=str(data["uniprot_id"]).upper() if data.get("uniprot_id") else None,
        receptor_pdb=str(data["receptor_pdb"]) if data.get("receptor_pdb") else None,
        receptor_chains=[str(c) for c in data.get("receptor_chains", ["A"])],
        binder_chain=str(data.get("binder_chain", "B")),
        seed_sequence=str(seed_raw).strip().upper() if seed_raw else None,
        binder_length=binder_len,
        fixed_positions_1based=[int(p) for p in data.get("fixed_positions_1based", [])],
        motif_pattern=str(motif_raw).strip().upper() if motif_raw else None,
        hotspot_residues=[str(x) for x in data.get("hotspot_residues", [])],
        num_candidates=int(data.get("num_candidates", 48)),
        sampling_temps=[float(t) for t in data.get("sampling_temps", [0.1, 0.2, 0.3])],
        esm2_model_name=str(data.get("esm2_model_name", "facebook/esm2_t12_35M_UR50D")),
        mcmc_steps=int(data.get("mcmc_steps", 250)),
        seed=int(data.get("seed", 202701)),
        triage=triage,
        handoff=handoff,
    )
    cfg.validate()
    return cfg
