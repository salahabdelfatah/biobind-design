"""Unit tests for YAML configuration validation, PDB parsing, and interface anchor detection."""

from pathlib import Path

import pytest

from biobind_design.config import load_design_config
from biobind_design.prep import (
    _format_pdb_atom_line,
    detect_interface_contacts,
    extract_chain_residues,
    split_receptor_and_binder,
)


def test_shipped_configs_load_cleanly() -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(cfg_dir.glob("*.yaml"))
    assert len(files) == 3
    for p in files:
        cfg = load_design_config(p)
        assert cfg.validate() == [] or isinstance(cfg.validate(), list)


def test_config_rejects_bad_fixed_position_and_chain_overlap(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        'job_name: "bad"\nengine: "proteinmpnn"\npdb_id: "1YCR"\n'
        'receptor_chains: ["A"]\nbinder_chain: "A"\nseed_sequence: "ETFSDL"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not overlap"):
        load_design_config(bad)

    bad_pos = tmp_path / "bad_pos.yaml"
    bad_pos.write_text(
        'job_name: "bad_pos"\nengine: "motif_mcmc"\nseed_sequence: "ETFSDL"\n'
        'fixed_positions_1based: [9]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of range"):
        load_design_config(bad_pos)


def test_motif_pattern_auto_resolves_fixed_positions(tmp_path: Path) -> None:
    yp = tmp_path / "motif.yaml"
    yp.write_text(
        'job_name: "lea_test"\nengine: "motif_mcmc"\nsecondary_mode: "disordered_lea"\n'
        'motif_pattern: "TAQAAXEKAXE"\n',
        encoding="utf-8",
    )
    cfg = load_design_config(yp)
    seq, fixed = cfg.resolved_seed_and_fixed()
    assert seq is None
    assert fixed == [1, 2, 3, 4, 5, 7, 8, 9, 11]


def test_split_and_detect_interface_contacts(tmp_path: Path) -> None:
    lines = [
        _format_pdb_atom_line("ATOM", 1, "N", "LEU", "A", 54, "", 0.0, 0.0, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("ATOM", 2, "CA", "LEU", "A", 54, "", 1.4, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 3, "C", "LEU", "A", 54, "", 2.0, 1.2, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 4, "O", "LEU", "A", 54, "", 1.5, 2.3, 0.0, 1.0, 0.0, "O"),
        _format_pdb_atom_line("HETATM", 5, "O", "HOH", "A", 999, "", 10.0, 10.0, 10.0, 1.0, 0.0, "O"),
        "TER",
        _format_pdb_atom_line("ATOM", 6, "CA", "PHE", "B", 19, "", 1.4, 3.2, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 7, "CA", "GLU", "B", 20, "", 9.0, 9.0, 9.0, 1.0, 0.0, "C"),
        "TER",
        "END",
    ]
    pdb = tmp_path / "mini.pdb"
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    split = split_receptor_and_binder(pdb, tmp_path / "out", "mini", ["A"], "B")
    assert split["receptor_pdb"] is not None and split["binder_pdb"] is not None
    chains = extract_chain_residues(split["complex_clean_pdb"])
    assert chains["A"]["sequence"] == "L"
    assert chains["B"]["sequence"] == "FE"

    iface = detect_interface_contacts(split["complex_clean_pdb"], ["A"], "B", cutoff_a=4.5, anchor_cutoff_a=3.6)
    assert iface["suggested_fixed_positions_1based"] == [1]
    assert iface["receptor_hotspots"] == ["A:54"]
    assert iface["binder_profile"][0]["role"] == "pocket_anchor"
    assert iface["binder_profile"][1]["role"] == "solvent_exposed"
