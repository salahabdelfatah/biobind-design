"""Command-line interface (`biobind-design`) for config validation, profiling, interface inspection, and motif design."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from biobind_design.biophysics import profile_peptide_sequence
from biobind_design.config import load_design_config
from biobind_design.engines import run_biophysical_motif_mcmc
from biobind_design.handoff import export_to_biobind_dock
from biobind_design.plotting import (
    plot_helical_wheel,
    plot_pareto_design_landscape,
    plot_sequence_conservation_profile,
    plot_uversky_phase_diagram,
)
from biobind_design.prep import (
    detect_interface_contacts,
    fetch_rcsb_structure,
    split_receptor_and_binder,
)
from biobind_design.triage import rank_and_triage_candidates


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="biobind-design",
        description=(
            "Target-conditioned peptide & amphipathic helix design with biophysical/Uversky/"
            "developability triage and 1-command handoff to biobind-dock."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-config", help="Validate a YAML design job configuration.")
    p_val.add_argument("config", type=Path)

    p_prof = sub.add_parser("profile-sequence", help="Profile a peptide sequence and render a helical wheel.")
    p_prof.add_argument("--seq", required=True, help="Amino acid sequence (1-letter code)")
    p_prof.add_argument("--ph", type=float, default=7.4)
    p_prof.add_argument("--mode", default="alpha_helix", choices=["alpha_helix", "beta_strand", "linear_loop", "disordered_lea"])
    p_prof.add_argument("--out", type=Path, default=None, help="Optional folder to save JSON + helical wheel PNG")

    p_int = sub.add_parser("inspect-interface", help="Inspect receptor-binder contacts and suggest fixed anchors.")
    p_int.add_argument("--pdb", required=True, help="4-char RCSB PDB ID or local PDB path")
    p_int.add_argument("--receptor", default="A", help="Comma-separated receptor chain IDs")
    p_int.add_argument("--binder", default="B", help="Binder chain ID")
    p_int.add_argument("--out", type=Path, default=Path("work/interface"))

    p_mot = sub.add_parser("design-motif", help="Run fast offline motif/amphipathic/LEA MCMC design + triage + plots.")
    p_mot.add_argument("config", type=Path)
    p_mot.add_argument("--out", type=Path, default=Path("work/motif_design"))

    args = parser.parse_args(argv)

    if args.command == "validate-config":
        cfg = load_design_config(args.config)
        print(
            f"OK: {cfg.job_name} | engine={cfg.engine} | mode={cfg.secondary_mode} "
            f"| length={cfg.binder_length} | handoff={cfg.handoff.dock_engine}"
        )
        return 0

    if args.command == "profile-sequence":
        prof = profile_peptide_sequence(args.seq, ph=args.ph, secondary_mode=args.mode)
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "sequence_profile.json").write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
            angle = 160.0 if args.mode == "beta_strand" else 100.0
            plot_helical_wheel(prof["sequence"], args.out, "PeptideProfile", angle_deg=angle)
        print(json.dumps(prof, indent=2))
        return 0

    if args.command == "inspect-interface":
        args.out.mkdir(parents=True, exist_ok=True)
        pdb_arg = Path(args.pdb)
        if pdb_arg.is_file():
            src_pdb = pdb_arg
        else:
            code = args.pdb.strip()
            if len(code) != 4 or not code.isalnum():
                raise FileNotFoundError(f"PDB file not found: {pdb_arg}")
            src_pdb = fetch_rcsb_structure(code, args.out)
        rec_chains = [c.strip() for c in args.receptor.split(",") if c.strip()]
        split = split_receptor_and_binder(src_pdb, args.out / "prepared", src_pdb.stem, rec_chains, args.binder)
        report = detect_interface_contacts(split["complex_clean_pdb"], rec_chains, args.binder)
        (args.out / "interface_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "design-motif":
        cfg = load_design_config(args.config)
        if cfg.engine != "motif_mcmc":
            print(
                f"Note: config engine={cfg.engine!r}; running offline biophysical motif MCMC instead.",
                file=sys.stderr,
            )
        args.out.mkdir(parents=True, exist_ok=True)
        seed_seq, fixed_pos = cfg.resolved_seed_and_fixed()
        cands = run_biophysical_motif_mcmc(
            length=cfg.binder_length,
            seed_sequence=seed_seq,
            fixed_positions_1based=fixed_pos,
            motif_pattern=cfg.motif_pattern,
            secondary_mode=cfg.secondary_mode,
            num_candidates=cfg.num_candidates,
            mcmc_steps=cfg.mcmc_steps,
            disallow_cysteine=cfg.triage.disallow_cysteine,
            seed=cfg.seed,
            ph=cfg.triage.ph,
            min_gravy=cfg.triage.min_gravy,
            max_gravy=cfg.triage.max_gravy,
            max_liabilities=cfg.triage.max_liabilities,
        )
        ranked_df = rank_and_triage_candidates(cands, cfg, wt_sequence=seed_seq)
        sum_dir = args.out / "summary"
        plot_dir = args.out / "plots"
        sum_dir.mkdir(parents=True, exist_ok=True)
        ranked_df.to_csv(sum_dir / f"{cfg.job_name}_candidates.csv", index=False)

        if not ranked_df.empty:
            top_seq = str(ranked_df.iloc[0]["sequence"])
            angle = 160.0 if cfg.secondary_mode == "beta_strand" else 100.0
            plot_helical_wheel(top_seq, plot_dir, cfg.job_name, angle_deg=angle, title_tag=f"Rank #1: {top_seq}")
            plot_pareto_design_landscape(ranked_df, plot_dir, cfg.job_name)
            plot_sequence_conservation_profile(ranked_df["sequence"].tolist(), plot_dir, cfg.job_name, wt_sequence=seed_seq)
            plot_uversky_phase_diagram(ranked_df, plot_dir, cfg.job_name)

        exported = export_to_biobind_dock(ranked_df, cfg, args.out)
        print(
            json.dumps(
                {
                    "job_name": cfg.job_name,
                    "n_candidates": len(ranked_df),
                    "n_passing": int(ranked_df["passes_triage"].sum()) if not ranked_df.empty else 0,
                    "n_exported": len(exported),
                    "top_candidate": str(ranked_df.iloc[0]["sequence"]) if not ranked_df.empty else None,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
