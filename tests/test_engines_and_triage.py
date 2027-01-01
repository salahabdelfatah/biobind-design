"""Offline tests for ProteinMPNN JSONL/FASTA helpers, ESM-2 scorer callback, motif MCMC, RFdiffusion cmd, and Pareto triage."""

import json
from pathlib import Path

import numpy as np

from biobind_design.config import DesignJobConfig, TriageConfig
from biobind_design.engines import (
    build_rfdiffusion_command,
    collect_rfdiffusion_backbones,
    parse_proteinmpnn_fasta,
    prepare_proteinmpnn_jsonl,
    run_biophysical_motif_mcmc,
    run_esm2_mcmc_design,
)
from biobind_design.prep import _format_pdb_atom_line
from biobind_design.triage import (
    compute_pareto_tiers,
    rank_and_triage_candidates,
    sequence_identity,
)


def test_prepare_proteinmpnn_jsonl_and_parse_fasta(tmp_path: Path) -> None:
    lines = [
        _format_pdb_atom_line("ATOM", 1, "N", "ALA", "A", 1, "", 0.0, 0.0, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("ATOM", 2, "CA", "ALA", "A", 1, "", 1.4, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 3, "C", "ALA", "A", 1, "", 2.0, 1.3, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 4, "O", "ALA", "A", 1, "", 1.5, 2.3, 0.0, 1.0, 0.0, "O"),
        "TER",
        _format_pdb_atom_line("ATOM", 5, "N", "PHE", "B", 1, "", 5.0, 0.0, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("ATOM", 6, "CA", "PHE", "B", 1, "", 6.4, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 7, "C", "PHE", "B", 1, "", 7.0, 1.3, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 8, "O", "PHE", "B", 1, "", 6.5, 2.3, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("ATOM", 9, "CA", "TRP", "B", 2, "", 9.0, 0.0, 0.0, 1.0, 0.0, "C"),
        "TER",
        "END",
    ]
    pdb = tmp_path / "cplx.pdb"
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    files = prepare_proteinmpnn_jsonl(pdb, tmp_path / "jsonl", receptor_chains=["A"], binder_chain="B", fixed_positions_1based=[1])
    parsed = json.loads(files["parsed_pdbs_jsonl"].read_text(encoding="utf-8").strip())
    assigned = json.loads(files["assigned_pdbs_jsonl"].read_text(encoding="utf-8").strip())
    fixed = json.loads(files["fixed_pdbs_jsonl"].read_text(encoding="utf-8").strip())

    assert parsed["num_of_chains"] == 2
    assert parsed["seq_chain_B"] == "FW"
    assert assigned["cplx"] == [["B"], ["A"]]
    assert fixed["cplx"]["B"] == [1]
    assert fixed["cplx"]["A"] == []

    fa = tmp_path / "cplx.fa"
    fa.write_text(
        ">cplx, score=1.5000, global_score=1.6000, fixed_chains=['A'], designed_chains=['B']\n"
        "FW/A\n"
        ">T=0.1, sample=1, score=0.9123, global_score=1.1045, seq_recovery=0.5000\n"
        "FY/A\n"
        ">T=0.2, sample=2, score=1.0220, global_score=1.2011, seq_recovery=0.5000\n"
        "FL/A\n",
        encoding="utf-8",
    )
    wt, cands = parse_proteinmpnn_fasta(fa, binder_chain_index=0)
    assert wt == "FW"
    assert len(cands) == 2
    assert cands[0]["sequence"] == "FY"
    assert abs(cands[0]["mpnn_score"] - 0.9123) < 1e-6

    # Also verify single-designed-chain format (no '/' separator; ProteinMPNN emits designed chains only)
    fa_single = tmp_path / "cplx_single.fa"
    fa_single.write_text(
        ">cplx, score=1.5000, global_score=1.6000, fixed_chains=['A'], designed_chains=['B']\n"
        "FW\n"
        ">T=0.1, sample=1, score=0.9123, global_score=1.1045, seq_recovery=0.5000\n"
        "FY\n",
        encoding="utf-8",
    )
    wt_s, cands_s = parse_proteinmpnn_fasta(fa_single, binder_chain_index=0)
    assert wt_s == "FW"
    assert len(cands_s) == 1
    assert cands_s[0]["sequence"] == "FY"


def test_motif_mcmc_and_esm2_callback_respect_fixed_motif() -> None:
    motif = "XXFXXXWXXLXX"
    cands = run_biophysical_motif_mcmc(
        motif_pattern=motif,
        secondary_mode="alpha_helix",
        num_candidates=16,
        mcmc_steps=40,
        disallow_cysteine=True,
        seed=42,
    )
    assert len(cands) >= 4
    for c in cands:
        s = c["sequence"]
        assert len(s) == len(motif)
        assert s[2] == "F" and s[6] == "W" and s[9] == "L"
        assert "C" not in s

    e_cands = run_esm2_mcmc_design(
        seed_sequence="ETFSDLWKLLPEN",
        fixed_positions_1based=[3, 7, 10],
        num_candidates=8,
        mcmc_steps=20,
        seed=7,
        scorer_fn=lambda seq: -1.5 + 0.05 * seq.count("A"),
    )
    assert e_cands and "esm2_pll_mean" in e_cands[0]
    assert e_cands[0]["sequence"][2] == "F"
    assert e_cands[0]["sequence"][6] == "W"
    assert e_cands[0]["sequence"][9] == "L"


def test_rfdiffusion_command_and_pareto_triage(tmp_path: Path) -> None:
    bb_dir = tmp_path / "rfd"
    bb_dir.mkdir()
    (bb_dir / "design_0.pdb").write_text("ATOM " + "1" * 250 + "\n", encoding="utf-8")
    cmd = build_rfdiffusion_command(tmp_path / "rec.pdb", bb_dir / "out", "A25-109/0 12-16", hotspot_res=["A:54", "A:58"], num_designs=4)
    assert any("ppi.hotspot_res=[A54,A58]" in x for x in cmd)
    assert len(collect_rfdiffusion_backbones(bb_dir)) == 1

    tiers = compute_pareto_tiers(np.array([[1.0, 1.0], [0.5, 0.5], [1.2, 0.8], [0.8, 1.2]]))
    assert tiers == [1, 2, 1, 1]
    assert abs(sequence_identity("ABCD", "ABCE") - 0.75) < 1e-6

    cfg = DesignJobConfig(
        job_name="triage_test",
        engine="proteinmpnn",
        secondary_mode="alpha_helix",
        pdb_id="1YCR",
        triage=TriageConfig(min_mutations_vs_wt=2, max_identity_vs_wt=0.85, top_k_export=2, min_mu_h=0.10),
    )
    cands = [
        {"candidate_id": "c1", "sequence": "ETFSDLWKLLPEN", "mpnn_score": 0.90},  # WT -> fails novelty
        {"candidate_id": "c2", "sequence": "AKFAELWKALAEK", "mpnn_score": 0.82},  # clean
        {"candidate_id": "c3", "sequence": "EKFAQLWKELARK", "mpnn_score": 0.85},  # clean, diverse
        {"candidate_id": "c4", "sequence": "EKFCDLWKLLPEN", "mpnn_score": 0.70},  # Cys -> fails dev
    ]
    df = rank_and_triage_candidates(cands, cfg, wt_sequence="ETFSDLWKLLPEN")
    assert int(df["passes_triage"].sum()) >= 2
    assert int(df["selected_for_handoff"].sum()) == 2
    cys_row = df[df["candidate_id"] == "c4"].iloc[0]
    assert bool(cys_row["passes_triage"]) is False
    wt_row = df[df["candidate_id"] == "c1"].iloc[0]
    assert bool(wt_row["passes_triage"]) is False
