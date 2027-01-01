"""Offline tests for 300-DPI figures, biobind-dock YAML handoff schema, and CLI subcommands."""

import json
from pathlib import Path

import yaml

from biobind_design.cli import main as cli_main
from biobind_design.config import DesignJobConfig, HandoffDockConfig, TriageConfig
from biobind_design.engines import run_biophysical_motif_mcmc
from biobind_design.handoff import export_to_biobind_dock
from biobind_design.plotting import (
    plot_helical_wheel,
    plot_pareto_design_landscape,
    plot_sequence_conservation_profile,
    plot_uversky_phase_diagram,
)
from biobind_design.triage import rank_and_triage_candidates


def test_plotting_suite_and_handoff_export(tmp_path: Path) -> None:
    cfg = DesignJobConfig(
        job_name="1YCR_Test",
        engine="motif_mcmc",
        secondary_mode="disordered_lea",
        pdb_id="1YCR",
        uniprot_id="Q00987",
        motif_pattern="TAQAAKEKAXETAQAAKEKAXE",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, top_k_export=2, min_mu_h=0.10, max_liabilities=1),
        handoff=HandoffDockConfig(dock_engine="boltz2", pocket_mode="blind_cofold", num_dock_poses=5, md_production_ns=20.0),
    )
    cands = run_biophysical_motif_mcmc(
        motif_pattern=cfg.motif_pattern,
        secondary_mode=cfg.secondary_mode,
        num_candidates=12,
        mcmc_steps=30,
        seed=123,
    )
    df = rank_and_triage_candidates(cands, cfg)
    assert not df.empty

    pdir = tmp_path / "plots"
    top_seq = str(df.iloc[0]["sequence"])
    p1 = plot_helical_wheel(top_seq, pdir, cfg.job_name)
    p2 = plot_pareto_design_landscape(df, pdir, cfg.job_name)
    p3 = plot_sequence_conservation_profile(df["sequence"].tolist(), pdir, cfg.job_name)
    p4 = plot_uversky_phase_diagram(df, pdir, cfg.job_name)
    for p in (p1, p2, p3, p4):
        assert p.is_file() and p.stat().st_size > 5000

    exported = export_to_biobind_dock(df, cfg, tmp_path / "out", receptor_sequences={"A": "SQIPASEQET"})
    assert len(exported) == 2
    dock_yaml = yaml.safe_load(Path(exported[0]["biobind_dock_yaml"]).read_text(encoding="utf-8"))
    # Verify exact compatibility with biobind-dock DockJobConfig schema
    assert dock_yaml["binder_type"] == "peptide"
    assert dock_yaml["engine"] == "boltz2"
    assert dock_yaml["receptor_chains"] == ["A"]
    assert dock_yaml["binder_chains"] == ["B"]
    assert dock_yaml["binder_sequence"] == exported[0]["sequence"]
    assert dock_yaml["pocket"]["mode"] == "blind_cofold"
    assert dock_yaml["handoff"]["force_field"] == "charmm36m"

    boltz_yaml = yaml.safe_load(Path(exported[0]["boltz2_yaml"]).read_text(encoding="utf-8"))
    assert boltz_yaml["version"] == 1
    assert len(boltz_yaml["sequences"]) == 2
    assert (tmp_path / "out" / "biobind_dock_handoff" / "designed_candidates.fasta").is_file()


def test_cli_profile_and_validate_config(tmp_path: Path, capsys) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "motif_lea_amphipathic_helix.yaml"
    assert cli_main(["validate-config", str(cfg_path)]) == 0
    assert "OK:" in capsys.readouterr().out

    out_dir = tmp_path / "prof"
    assert cli_main(["profile-sequence", "--seq", "TAQAAKEKAAETAQAAKEKAAE", "--mode", "disordered_lea", "--out", str(out_dir)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["length"] == 22
    assert (out_dir / "PeptideProfile_helical_wheel.png").is_file()
