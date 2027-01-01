"""1-command handoff exporting top designed peptides straight into `biobind-dock` (and `Boltz-2`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from biobind_design.config import DesignJobConfig


def write_standalone_boltz_yaml(
    out_yaml: str | Path,
    receptor_sequences: dict[str, str],
    binder_sequence: str,
    binder_chain_id: str = "B",
) -> Path:
    """Write a standalone sequence-only Boltz-2 YAML (`version: 1`) for immediate co-folding."""
    entries: list[dict[str, Any]] = []
    for ch, seq in receptor_sequences.items():
        entries.append({"protein": {"id": ch, "sequence": seq.strip().upper()}})
    entries.append({"protein": {"id": binder_chain_id, "sequence": binder_sequence.strip().upper()}})

    target = Path(out_yaml)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump({"version": 1, "sequences": entries}, sort_keys=False), encoding="utf-8")
    return target


def export_to_biobind_dock(
    ranked_df: pd.DataFrame,
    cfg: DesignJobConfig,
    out_dir: str | Path,
    receptor_sequences: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Export top diversity-selected peptides as FASTA + schema-valid `biobind-dock` YAML jobs."""
    if ranked_df.empty:
        return []

    odir = Path(out_dir) / "biobind_dock_handoff"
    odir.mkdir(parents=True, exist_ok=True)

    # biobind-dock requires pdb_id or receptor_pdb (it has no receptor_sequences field).
    # Standalone Boltz-2 YAML only requires receptor_sequences.
    has_dock_receptor = bool(cfg.pdb_id or cfg.receptor_pdb)
    has_boltz_seqs = bool(receptor_sequences)
    if has_dock_receptor and cfg.handoff.pocket_mode == "hotspot_residues" and not cfg.hotspot_residues:
        raise ValueError(
            "handoff.pocket_mode='hotspot_residues' requires non-empty cfg.hotspot_residues."
        )

    if "selected_for_handoff" in ranked_df.columns and ranked_df["selected_for_handoff"].astype(bool).any():
        picked = ranked_df[ranked_df["selected_for_handoff"].astype(bool)].copy()
    else:
        picked = ranked_df.head(cfg.triage.top_k_export).copy()

    fasta_lines: list[str] = []
    manifest: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(picked.iterrows(), start=1):
        seq = str(row["sequence"]).strip().upper()
        cand_id = str(row.get("candidate_id") or f"{cfg.job_name}_cand_{idx:02d}")
        safe_job = f"{cfg.job_name}_{cand_id}".replace(" ", "_")

        cdir = odir / cand_id
        cdir.mkdir(parents=True, exist_ok=True)

        if not has_dock_receptor:
            fasta_lines.append(
                f">{cand_id}|rank={int(row.get('rank', idx))}|tier={int(row.get('pareto_tier', 1))}"
                f"|muH={float(row.get('mu_h', 0.0)):.3f}|charge={float(row.get('net_charge', 0.0)):.2f}"
            )
            fasta_lines.append(seq)
            if has_boltz_seqs:
                bp = write_standalone_boltz_yaml(
                    cdir / f"{cand_id}_boltz2.yaml",
                    receptor_sequences=receptor_sequences,  # type: ignore[arg-type]
                    binder_sequence=seq,
                    binder_chain_id=cfg.binder_chain,
                )
                manifest.append(
                    {
                        "candidate_id": cand_id,
                        "sequence": seq,
                        "rank": int(row.get("rank", idx)),
                        "pareto_tier": int(row.get("pareto_tier", 1)),
                        "target_free": False,
                        "biobind_dock_yaml": None,
                        "boltz2_yaml": str(bp),
                        "note": (
                            "Sequence-only receptor supplied via receptor_sequences: wrote "
                            "standalone Boltz-2 YAML, skipped biobind-dock YAML (requires pdb_id "
                            "or receptor_pdb)."
                        ),
                        "next_step_cli": f"boltz predict {bp.name}",
                    }
                )
            else:
                manifest.append(
                    {
                        "candidate_id": cand_id,
                        "sequence": seq,
                        "rank": int(row.get("rank", idx)),
                        "pareto_tier": int(row.get("pareto_tier", 1)),
                        "target_free": True,
                        "biobind_dock_yaml": None,
                        "boltz2_yaml": None,
                        "note": (
                            "No receptor defined (pdb_id, receptor_pdb and receptor_sequences are "
                            "all unset), so no biobind-dock job was written. Set one of them to "
                            "dock this peptide, or take the FASTA straight to biobind-md for "
                            "free-peptide MD."
                        ),
                        "next_step_cli": None,
                    }
                )
            continue

        dock_cfg: dict[str, Any] = {
            "job_name": safe_job,
            "pdb_id": cfg.pdb_id,
            "uniprot_id": cfg.uniprot_id,
            "receptor_pdb": cfg.receptor_pdb,
            "binder_type": "peptide",
            "engine": cfg.handoff.dock_engine,
            "receptor_chains": list(cfg.receptor_chains),
            "binder_chains": [cfg.binder_chain],
            "binder_sequence": seq,
            "num_poses": int(cfg.handoff.num_dock_poses),
            "exhaustiveness": 16,
            "seed": int(cfg.seed + idx),
            "randomize_input_pose": True,
            # biobind-dock resolves functional sites from uniprot_id, falling back to pdb_id.
            # Asking it to validate with neither present would fail downstream, not here.
            "validate_uniprot": bool(
                cfg.handoff.validate_uniprot and (cfg.uniprot_id or cfg.pdb_id)
            ),
            "pocket": {
                "mode": cfg.handoff.pocket_mode,
                "hotspot_residues": list(cfg.hotspot_residues) if cfg.handoff.pocket_mode == "hotspot_residues" else [],
                "padding_a": 10.0,
                "min_box_size_a": 20.0,
                "max_box_size_a": 36.0,
                "top_k_pockets": 1,
                "max_distance_a": 6.0,
            },
            "handoff": {
                "export_top_n": 1,
                "production_ns": float(cfg.handoff.md_production_ns),
                "force_field": "charmm36m",
            },
        }
        yaml_path = cdir / f"{cand_id}_biobind_dock.yaml"
        yaml_path.write_text(yaml.safe_dump(dock_cfg, sort_keys=False), encoding="utf-8")

        boltz_path: str | None = None
        if receptor_sequences:
            bp = write_standalone_boltz_yaml(
                cdir / f"{cand_id}_boltz2.yaml",
                receptor_sequences=receptor_sequences,
                binder_sequence=seq,
                binder_chain_id=cfg.binder_chain,
            )
            boltz_path = str(bp)

        fasta_lines.append(
            f">{cand_id}|rank={int(row.get('rank', idx))}|tier={int(row.get('pareto_tier', 1))}"
            f"|muH={float(row.get('mu_h', 0.0)):.3f}|charge={float(row.get('net_charge', 0.0)):.2f}"
        )
        fasta_lines.append(seq)

        manifest.append(
            {
                "candidate_id": cand_id,
                "sequence": seq,
                "rank": int(row.get("rank", idx)),
                "pareto_tier": int(row.get("pareto_tier", 1)),
                "biobind_dock_yaml": str(yaml_path),
                "boltz2_yaml": boltz_path,
                "next_step_cli": f"biobind-dock validate-config {yaml_path.name}",
            }
        )

    fasta_path = odir / "designed_candidates.fasta"
    fasta_path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    (odir / "handoff_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
