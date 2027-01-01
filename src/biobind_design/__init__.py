"""biobind-design: Target-conditioned peptide & amphipathic helix design with triage and biobind-dock handoff."""

from typing import TYPE_CHECKING, Any

from biobind_design.biophysics import (
    assess_developability,
    compute_gravy,
    compute_helicity_and_salt_bridges,
    compute_hydrophobic_moment,
    compute_isoelectric_point,
    compute_max_window_mu_h,
    compute_molecular_weight_da,
    compute_net_charge,
    compute_uversky_disorder_metrics,
    profile_peptide_sequence,
)
from biobind_design.config import (
    DesignJobConfig,
    HandoffDockConfig,
    TriageConfig,
    load_design_config,
)
from biobind_design.engines import (
    build_rfdiffusion_command,
    collect_rfdiffusion_backbones,
    parse_proteinmpnn_fasta,
    prepare_proteinmpnn_jsonl,
    run_biophysical_motif_mcmc,
    run_esm2_mcmc_design,
    run_proteinmpnn_design,
    score_sequences_esm2_pll,
)
from biobind_design.handoff import export_to_biobind_dock, write_standalone_boltz_yaml
from biobind_design.prep import (
    detect_interface_contacts,
    extract_chain_residues,
    fetch_rcsb_structure,
    split_receptor_and_binder,
)
from biobind_design.triage import (
    compute_pareto_tiers,
    rank_and_triage_candidates,
    sequence_identity,
)

if TYPE_CHECKING:
    from biobind_design.plotting import (
        WHEEL_BASE_R,
        WHEEL_MIN_GAP,
        WHEEL_NODE_R,
        WHEEL_RING_STEP,
        compute_wheel_coords,
        plot_helical_wheel,
        plot_pareto_design_landscape,
        plot_sequence_conservation_profile,
        plot_uversky_phase_diagram,
        position_information_bits,
        uversky_axis_limits,
        wheel_period,
    )

_PLOTTING_EXPORTS = {
    "WHEEL_BASE_R",
    "WHEEL_MIN_GAP",
    "WHEEL_NODE_R",
    "WHEEL_RING_STEP",
    "compute_wheel_coords",
    "plot_helical_wheel",
    "plot_pareto_design_landscape",
    "plot_sequence_conservation_profile",
    "plot_uversky_phase_diagram",
    "position_information_bits",
    "uversky_axis_limits",
    "wheel_period",
}


def __getattr__(name: str) -> Any:
    if name in _PLOTTING_EXPORTS:
        from biobind_design import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.1.0"

__all__ = [
    "DesignJobConfig",
    "HandoffDockConfig",
    "TriageConfig",
    "WHEEL_BASE_R",
    "WHEEL_MIN_GAP",
    "WHEEL_NODE_R",
    "WHEEL_RING_STEP",
    "__version__",
    "assess_developability",
    "build_rfdiffusion_command",
    "collect_rfdiffusion_backbones",
    "compute_gravy",
    "compute_helicity_and_salt_bridges",
    "compute_hydrophobic_moment",
    "compute_isoelectric_point",
    "compute_max_window_mu_h",
    "compute_molecular_weight_da",
    "compute_net_charge",
    "compute_pareto_tiers",
    "compute_uversky_disorder_metrics",
    "compute_wheel_coords",
    "detect_interface_contacts",
    "export_to_biobind_dock",
    "extract_chain_residues",
    "fetch_rcsb_structure",
    "load_design_config",
    "parse_proteinmpnn_fasta",
    "plot_helical_wheel",
    "plot_pareto_design_landscape",
    "plot_sequence_conservation_profile",
    "plot_uversky_phase_diagram",
    "position_information_bits",
    "prepare_proteinmpnn_jsonl",
    "profile_peptide_sequence",
    "rank_and_triage_candidates",
    "run_biophysical_motif_mcmc",
    "run_esm2_mcmc_design",
    "run_proteinmpnn_design",
    "score_sequences_esm2_pll",
    "sequence_identity",
    "split_receptor_and_binder",
    "uversky_axis_limits",
    "wheel_period",
    "write_standalone_boltz_yaml",
]
