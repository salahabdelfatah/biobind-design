"""Regression tests pinning defects found in the pre-release and adversarial reviews of biobind-design.

Tests are written to inspect real implementation geometry, artists, and edge cases rather than
re-declaring local layout constants.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle

from biobind_design.biophysics import (
    assess_developability,
    compute_gravy,
    compute_isoelectric_point,
    compute_net_charge,
    compute_uversky_disorder_metrics,
    profile_peptide_sequence,
)
from biobind_design.cli import main as cli_main
from biobind_design.config import (
    STANDARD_AA,
    DesignJobConfig,
    HandoffDockConfig,
    TriageConfig,
)
from biobind_design.engines import (
    _biophysical_objective,
    proteinmpnn_omit_aas_arg,
    run_biophysical_motif_mcmc,
    score_sequences_esm2_pll,
)
from biobind_design.handoff import export_to_biobind_dock
from biobind_design.plotting import (
    WHEEL_MIN_GAP,
    WHEEL_NODE_R,
    compute_wheel_coords,
    plot_helical_wheel,
    plot_uversky_phase_diagram,
    position_information_bits,
    uversky_axis_limits,
    wheel_period,
)
from biobind_design.prep import (
    _format_pdb_atom_line,
    detect_interface_contacts,
    extract_chain_residues,
    split_receptor_and_binder,
)
from biobind_design.triage import compute_pareto_tiers, rank_and_triage_candidates

# ---------------------------------------------------------------------------
# ProteinMPNN CLI contract
# ---------------------------------------------------------------------------

def test_omit_aas_always_retains_proteinmpnn_default_x() -> None:
    """`--omit_AAs C` replaces ProteinMPNN's default `X`, re-enabling unknown-residue sampling."""
    assert "X" in proteinmpnn_omit_aas_arg("C")
    assert proteinmpnn_omit_aas_arg("C") == "CX"
    assert proteinmpnn_omit_aas_arg("") == "X"
    assert proteinmpnn_omit_aas_arg(None) == "X"
    assert proteinmpnn_omit_aas_arg("cx") == "CX"  # case-insensitive, de-duplicated
    assert proteinmpnn_omit_aas_arg("C, M") == "CMX"  # strips commas/whitespace
    assert set(proteinmpnn_omit_aas_arg("CM")) <= set(STANDARD_AA) | {"X"}
    with pytest.raises(ValueError, match="invalid characters"):
        proteinmpnn_omit_aas_arg("CB")
    with pytest.raises(ValueError, match="all 20 standard"):
        proteinmpnn_omit_aas_arg(STANDARD_AA)


# ---------------------------------------------------------------------------
# Helical wheel projection geometry (inspected from real Matplotlib artists)
# ---------------------------------------------------------------------------

def test_wheel_period_is_angle_dependent() -> None:
    """A 160 deg beta wheel repeats every 9 residues, not 18 as a hard-coded split assumed."""
    assert wheel_period(100.0) == 18
    assert wheel_period(160.0) == 9
    assert wheel_period(180.0) == 2
    assert wheel_period(102.86) > 100  # non-repeating angles must not fold onto themselves


@pytest.mark.parametrize(
    "angle,n",
    [(100.0, 22), (160.0, 13), (100.0, 40), (102.86, 15)],
)
def test_wheel_rings_separate_every_residue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, angle: float, n: int
) -> None:
    """Rendered Circle patches for all residue nodes must stay separated by >= WHEEL_MIN_GAP."""
    captured_axes = []
    real_subplots = plt.subplots

    def _capture_subplots(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        captured_axes.append(ax)
        return fig, ax

    monkeypatch.setattr(plt, "subplots", _capture_subplots)
    seq = (STANDARD_AA * ((n // len(STANDARD_AA)) + 1))[:n]
    plot_helical_wheel(seq, tmp_path, f"Wheel_{n}", angle_deg=angle)

    assert len(captured_axes) == 1
    node_circles = [
        p
        for p in captured_axes[0].patches
        if isinstance(p, Circle) and math.isclose(p.get_radius(), WHEEL_NODE_R, abs_tol=1e-6)
    ]
    assert len(node_circles) == n
    min_center_dist = 2.0 * WHEEL_NODE_R + WHEEL_MIN_GAP - 1e-6
    pts = [c.get_center() for c in node_circles]
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            assert d >= min_center_dist, (
                f"rendered nodes {i + 1} and {j + 1} are {d:.4f} apart; "
                f"need >= {min_center_dist:.3f} for {2 * WHEEL_NODE_R:.3f}-wide nodes"
            )

    # Confirm helper matches rendered patches directly
    helper_pts, _ = compute_wheel_coords(n, angle)
    for (hx, hy), (px, py) in zip(helper_pts, pts):
        assert math.isclose(hx, px, abs_tol=1e-9)
        assert math.isclose(hy, py, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Uversky charge-hydropathy: metric and plotted polygons must agree
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "seq",
    [
        "TAQAAKEKAAETAQAAKEKAAE",  # LEA-like: high charge, low hydropathy -> disordered
        "ILIVLFILVLFIL",           # hydrophobic, uncharged -> compact
        "KEKEKEKEKEKEK",           # highly charged -> disordered
        "ETFSDLWKLLPEN",           # p53 transactivation peptide
        "AAAAAAAAAA",              # neutral, mid hydropathy
    ],
)
def test_uversky_classification_matches_boundary_line(seq: str) -> None:
    """`is_intrinsically_disordered` must mean above `<R> = 2.785<H> - 1.151`."""
    m = compute_uversky_disorder_metrics(seq)
    h = m["mean_norm_hydropathy"]
    r = m["mean_abs_charge"]
    above_line = r > (2.785 * h - 1.151)
    assert bool(m["is_intrinsically_disordered"]) is bool(above_line)
    assert m["uversky_boundary"] == pytest.approx((r + 1.151) / 2.785)
    assert (m["uversky_gap"] > 0) is above_line


def test_normalized_hydropathy_is_unit_scaled() -> None:
    """Kyte-Doolittle runs -4.5..+4.5; Uversky needs it mapped onto [0, 1]."""
    assert compute_uversky_disorder_metrics("I" * 10)["mean_norm_hydropathy"] == pytest.approx(1.0)
    assert compute_uversky_disorder_metrics("R" * 10)["mean_norm_hydropathy"] == pytest.approx(0.0)


def test_uversky_plot_shading_orientation_and_full_extent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shaded disordered/compact PolyCollections and boundary line must span widened axes."""
    captured_axes = []
    real_subplots = plt.subplots

    def _capture_subplots(*args, **kwargs):
        fig, ax = real_subplots(*args, **kwargs)
        captured_axes.append(ax)
        return fig, ax

    monkeypatch.setattr(plt, "subplots", _capture_subplots)
    df = pd.DataFrame(
        {
            "mean_norm_hydropathy": [0.05, 0.95],
            "mean_abs_charge": [0.90, 0.01],
            "mu_h": [0.2, 0.4],
        }
    )
    plot_uversky_phase_diagram(df, tmp_path, "WideUversky")
    ax = captured_axes[0]
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    assert x_lo < 0.05 and x_hi > 0.95 and y_hi > 0.90 and y_lo < 0.0

    polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(polys) == 2
    by_label = {c.get_label(): np.vstack([p.vertices for p in c.get_paths()]) for c in polys}
    dis_v = by_label["Disordered / Solubilizing (IDP/LEA)"]
    cmp_v = by_label["Compact / Folded-Like"]
    assert dis_v[:, 0].min() == pytest.approx(x_lo)
    assert dis_v[:, 0].max() == pytest.approx(x_hi)
    assert cmp_v[:, 0].min() == pytest.approx(x_lo)
    assert cmp_v[:, 0].max() == pytest.approx(x_hi)
    # Disordered region lies strictly above compact region in mean y-value
    assert dis_v[:, 1].mean() > cmp_v[:, 1].mean()
    # Boundary line spans full [x_lo, x_hi]
    line = next(ln for ln in ax.lines if "Uversky Boundary" in ln.get_label())
    lx = np.asarray(line.get_xdata(), dtype=float)
    assert lx.min() == pytest.approx(x_lo)
    assert lx.max() == pytest.approx(x_hi)


# ---------------------------------------------------------------------------
# Core biophysics against hand-checkable values
# ---------------------------------------------------------------------------

def test_henderson_hasselbalch_and_pi_are_self_consistent() -> None:
    for seq in ("KKKKK", "EEEEE", "ETFSDLWKLLPEN", "TAQAAKEKAAETAQAAKEKAAE"):
        pi = compute_isoelectric_point(seq)
        assert 0.0 <= pi <= 14.0
        assert compute_net_charge(seq, ph=pi) == pytest.approx(0.0, abs=1e-6)
        assert compute_net_charge(seq, ph=pi - 2.0) > 0.0
        assert compute_net_charge(seq, ph=pi + 2.0) < 0.0
    assert compute_isoelectric_point("KKKKK") > compute_isoelectric_point("EEEEE")


def test_gravy_matches_kyte_doolittle_table() -> None:
    assert compute_gravy("I") == pytest.approx(4.5)
    assert compute_gravy("R") == pytest.approx(-4.5)
    assert compute_gravy("IR") == pytest.approx(0.0)


@pytest.mark.parametrize("mode", ["alpha_helix", "beta_strand", "linear_loop", "disordered_lea"])
@pytest.mark.parametrize("ph", [5.5, 7.4])
def test_include_pi_fast_path_changes_nothing_else(mode: str, ph: float) -> None:
    """The MCMC inner loop skips the bisection pI solve; no other field may move."""
    seq = "TAQAAKEKAAETAQAAKEKAAE"
    full = profile_peptide_sequence(seq, ph=ph, secondary_mode=mode)
    fast = profile_peptide_sequence(seq, ph=ph, secondary_mode=mode, include_pi=False)
    assert fast["pi"] is None and full["pi"] is not None
    assert {k: v for k, v in full.items() if k != "pi"} == {k: v for k, v in fast.items() if k != "pi"}


def test_biophysics_rejects_invalid_characters_and_flags_x() -> None:
    with pytest.raises(ValueError, match="invalid characters"):
        profile_peptide_sequence("ETF*DLWKLLPEN")
    dev = assess_developability("ETFXDLWKLLPEN", disallow_cysteine=True, max_liabilities=5)
    assert "unknown_residue" in dev["flags"]
    assert dev["passes_developability"] is False


# ---------------------------------------------------------------------------
# Sequence information content
# ---------------------------------------------------------------------------

def test_information_content_corrects_small_sample_bias() -> None:
    """With n sequences, uncorrected entropy is capped at log2(n)."""
    rng = np.random.default_rng(0)
    aas = list(STANDARD_AA)
    random_seqs = ["".join(rng.choice(aas, size=12)) for _ in range(8)]
    bits, _ = position_information_bits(random_seqs)
    uncorrected_floor = math.log2(20) - math.log2(len(random_seqs))
    assert max(bits) < uncorrected_floor, "random positions must not read as conserved"

    conserved = ["WWWWWWWWWWWW"] * 8
    c_bits, c_top = position_information_bits(conserved)
    assert min(c_bits) > max(bits)
    assert set(c_top) == {"W"}


def test_information_content_n3_does_not_collapse_conserved_position() -> None:
    """Exact binomial small-sample correction keeps conserved positions > 0.5 bits even at n=3."""
    seqs = ["WAE", "WKL", "WRT"]
    bits, top = position_information_bits(seqs)
    assert top[0] == "W"
    assert bits[0] > 0.5


def test_information_content_flags_fixed_design_positions() -> None:
    """Positions held fixed during design must dominate the conservation profile."""
    seqs = [s + "AC" for s in ("WQERTYIPKL", "WSDFGHNMKL", "WKLMNPQRKL", "WEDCVALMKL")]
    bits, top = position_information_bits(seqs)
    assert top[0] == "W" and bits[0] == max(bits)


# ---------------------------------------------------------------------------
# Pareto ranking, dedup merge, and missing-score penalties
# ---------------------------------------------------------------------------

def test_pareto_tiers_basic_domination() -> None:
    tiers = compute_pareto_tiers(np.array([[2.0, 2.0], [1.0, 1.0], [0.0, 0.0]]))
    assert tiers == [1, 2, 3]
    assert compute_pareto_tiers(np.array([[2.0, 0.0], [0.0, 2.0]])) == [1, 1]
    assert compute_pareto_tiers(np.empty((0, 2))) == []


def test_pareto_tiers_do_not_collapse_on_nan() -> None:
    """NaN rows must be mapped to worst-possible rather than promoted to tier 1."""
    tiers = compute_pareto_tiers(np.array([[2.0, 2.0], [1.0, 1.0], [np.nan, 0.5]]))
    assert tiers == [1, 2, 3]


def test_triage_dedup_merge_and_missing_ai_score_penalty() -> None:
    cfg = DesignJobConfig(
        job_name="MergeTest",
        engine="proteinmpnn",
        secondary_mode="alpha_helix",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, min_mu_h=0.0, max_liabilities=5),
    )
    cands = [
        {"candidate_id": "a", "sequence": "ETFSDLWKLLPEN", "mpnn_score": 1.2, "esm2_pll_mean": -1.1},
        {"candidate_id": "b", "sequence": "ETFSDLWKLLPEN", "mpnn_score": 0.8, "esm2_pll_mean": None},
        {"candidate_id": "c", "sequence": "AKFAELWKALAEK", "mpnn_score": 2.5, "esm2_pll_mean": -2.5},
        {"candidate_id": "d", "sequence": "EKFAQLWKELARK", "mpnn_score": None, "esm2_pll_mean": None},
    ]
    df = rank_and_triage_candidates(cands, cfg)
    assert len(df) == 3
    merged = df[df["sequence"] == "ETFSDLWKLLPEN"].iloc[0]
    assert merged["mpnn_score"] == pytest.approx(0.8)
    assert merged["esm2_pll_mean"] == pytest.approx(-1.1)  # None must never clobber valid score
    scored_low = df[df["sequence"] == "AKFAELWKALAEK"].iloc[0]
    unscored = df[df["sequence"] == "EKFAQLWKELARK"].iloc[0]
    assert unscored["ai_fitness_score"] < scored_low["ai_fitness_score"]


def test_zscore_handles_single_and_constant_rows() -> None:
    cfg = DesignJobConfig(
        job_name="Single",
        engine="motif_mcmc",
        secondary_mode="alpha_helix",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0),
    )
    df = rank_and_triage_candidates([{"candidate_id": "c1", "sequence": "ETFSDLWKLLPEN"}], cfg)
    assert len(df) == 1
    assert np.isfinite(df.loc[0, "composite_score"])
    df2 = rank_and_triage_candidates(
        [{"candidate_id": f"c{i}", "sequence": "ETFSDLWKLLPEN"} for i in range(4)], cfg
    )
    assert len(df2) == 1


# ---------------------------------------------------------------------------
# Handoff to biobind-dock & config consistency
# ---------------------------------------------------------------------------

def test_target_free_job_emits_no_unrunnable_dock_yaml(tmp_path: Path) -> None:
    """A de novo motif job with no receptor writes FASTA + manifest, no dock YAML."""
    cfg = DesignJobConfig(
        job_name="LEA_TargetFree", engine="motif_mcmc", secondary_mode="disordered_lea",
        pdb_id=None, uniprot_id=None, receptor_pdb=None,
        motif_pattern="TAQAAKEKAXETAQAAKEKAXE",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, top_k_export=3,
                            min_mu_h=0.10),
        handoff=HandoffDockConfig(pocket_mode="blind_cofold"),
    )
    cands = run_biophysical_motif_mcmc(
        motif_pattern=cfg.motif_pattern,
        secondary_mode=cfg.secondary_mode,
        num_candidates=6,
        mcmc_steps=25,
        seed=5,
        ph=cfg.triage.ph,
        min_gravy=cfg.triage.min_gravy,
        max_gravy=cfg.triage.max_gravy,
        max_liabilities=cfg.triage.max_liabilities,
    )
    df = rank_and_triage_candidates(cands, cfg)
    man = export_to_biobind_dock(df, cfg, tmp_path)
    assert man
    for entry in man:
        assert entry["target_free"] is True
        assert entry["biobind_dock_yaml"] is None
        assert "no biobind-dock job was written" in entry["note"]
    fasta = tmp_path / "biobind_dock_handoff" / "designed_candidates.fasta"
    assert fasta.is_file() and fasta.read_text(encoding="utf-8").count(">") == len(man)


def test_receptor_sequences_only_emits_boltz2_not_dock_yaml(tmp_path: Path) -> None:
    """When only receptor_sequences is provided, write Boltz-2 YAML but skip biobind-dock YAML."""
    cfg = DesignJobConfig(
        job_name="SeqOnly", engine="motif_mcmc", secondary_mode="alpha_helix",
        pdb_id=None, uniprot_id=None, receptor_pdb=None,
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, top_k_export=1),
    )
    df = rank_and_triage_candidates([{"candidate_id": "c1", "sequence": "ETFSDLWKLLPEN"}], cfg)
    man = export_to_biobind_dock(df, cfg, tmp_path, receptor_sequences={"A": "SQIPASEQET"})
    assert len(man) == 1
    assert man[0]["target_free"] is False
    assert man[0]["biobind_dock_yaml"] is None
    assert man[0]["boltz2_yaml"] is not None and Path(man[0]["boltz2_yaml"]).is_file()


def test_hotspot_residues_mode_requires_non_empty_hotspots() -> None:
    cfg = DesignJobConfig(
        job_name="BadHotspots", engine="motif_mcmc", pdb_id="1YCR",
        hotspot_residues=[],
        handoff=HandoffDockConfig(pocket_mode="hotspot_residues"),
    )
    with pytest.raises(ValueError, match="non-empty hotspot_residues"):
        cfg.validate()


def test_seed_and_motif_conflict_is_rejected() -> None:
    cfg = DesignJobConfig(
        job_name="Conflict", engine="motif_mcmc",
        seed_sequence="ETFSDL", motif_pattern="XXAXWX",
    )
    with pytest.raises(ValueError, match="conflicts with seed_sequence"):
        cfg.validate()
    with pytest.raises(ValueError, match="conflicts with seed_sequence"):
        cfg.resolved_seed_and_fixed()


def test_targeted_job_still_emits_dock_yaml(tmp_path: Path) -> None:
    cfg = DesignJobConfig(
        job_name="MDM2", engine="motif_mcmc", secondary_mode="alpha_helix",
        pdb_id="1YCR", uniprot_id="Q00987",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, top_k_export=2),
    )
    df = rank_and_triage_candidates(
        [{"candidate_id": f"c{i}", "sequence": s}
         for i, s in enumerate(["ETFSDLWKLLPEN", "ETFEDLWKLLREN", "KTFSDLWRLLPEA"])], cfg)
    man = export_to_biobind_dock(df, cfg, tmp_path)
    assert all(e.get("target_free") is not True for e in man)
    assert all(e["biobind_dock_yaml"] for e in man)


def test_validate_uniprot_disabled_when_nothing_to_resolve(tmp_path: Path) -> None:
    """biobind-dock resolves functional sites from uniprot_id or pdb_id; disable when both unset."""
    cfg = DesignJobConfig(
        job_name="NoUniProt", engine="motif_mcmc", secondary_mode="alpha_helix",
        pdb_id=None, uniprot_id=None, receptor_pdb="receptor.pdb",
        triage=TriageConfig(min_mutations_vs_wt=0, max_identity_vs_wt=1.0, top_k_export=1),
        handoff=HandoffDockConfig(validate_uniprot=True),
    )
    df = rank_and_triage_candidates([{"candidate_id": "c1", "sequence": "ETFSDLWKLLPEN"}], cfg)
    man = export_to_biobind_dock(df, cfg, tmp_path)
    doc = yaml.safe_load(Path(man[0]["biobind_dock_yaml"]).read_text(encoding="utf-8"))
    assert doc["validate_uniprot"] is False


# ---------------------------------------------------------------------------
# Design engine invariants & biophysical objective threading
# ---------------------------------------------------------------------------

def test_motif_and_fixed_positions_are_never_mutated() -> None:
    """Fixed anchors (e.g. the p53 Phe19/Trp23/Leu26 triad) must survive every design."""
    seed = "ETFSDLWKLLPEN"
    fixed = [3, 7, 10]
    out = run_biophysical_motif_mcmc(seed_sequence=seed, fixed_positions_1based=fixed,
                                     secondary_mode="alpha_helix", num_candidates=20,
                                     mcmc_steps=60, seed=11)
    assert len(out) > 1
    for cand in out:
        s = cand["sequence"]
        assert len(s) == len(seed)
        for pos in fixed:
            assert s[pos - 1] == seed[pos - 1], f"fixed position {pos} was mutated in {s}"

    motif = "TAQAAKEKAXETAQAAKEKAXE"
    for cand in run_biophysical_motif_mcmc(motif_pattern=motif, secondary_mode="disordered_lea",
                                           num_candidates=10, mcmc_steps=40, seed=12):
        s = cand["sequence"]
        assert len(s) == len(motif)
        for i, ch in enumerate(motif):
            if ch != "X":
                assert s[i] == ch


def test_biophysical_objective_threads_ph_and_gravy() -> None:
    s_acid = "HHHHAAKKEEHH"
    sc_low_ph = _biophysical_objective(s_acid, "disordered_lea", True, 5.0, -2.5, 0.8, 1)
    sc_high_ph = _biophysical_objective(s_acid, "disordered_lea", True, 7.4, -2.5, 0.8, 1)
    assert sc_low_ph != sc_high_ph

    s_hyd = "TAQAAKEKAIETAQAAKEKAIE"
    sc_loose = _biophysical_objective(s_hyd, "disordered_lea", True, 7.4, -2.5, 0.8, 0)
    sc_tight = _biophysical_objective(s_hyd, "disordered_lea", True, 7.4, -2.5, -1.5, 0)
    assert sc_tight < sc_loose


def test_beta_strand_objective_avoids_poly_arg_collapse() -> None:
    cands = run_biophysical_motif_mcmc(
        seed_sequence="DQLIDL",
        fixed_positions_1based=[6],
        secondary_mode="beta_strand",
        num_candidates=12,
        mcmc_steps=80,
        seed=202702,
    )
    assert cands
    top_seq = cands[0]["sequence"]
    assert top_seq[-1] == "L"
    assert top_seq.count("R") + top_seq.count("K") <= 3


def test_esm2_pll_validation_rejects_bad_chars() -> None:
    with pytest.raises(ValueError, match="non-standard characters"):
        score_sequences_esm2_pll(["ETF*DLWKLLPEN"], scorer_fn=lambda _: -1.0)
    with pytest.raises(ValueError, match="invalid characters"):
        score_sequences_esm2_pll(["ETFSDL"], context_prefix="A*B", scorer_fn=lambda _: -1.0)


def test_esm2_pll_chunked_matches_unchunked_with_mock_model() -> None:
    torch = pytest.importorskip("torch")

    class _MockTok:
        mask_token_id = 32
        unk_token_id = 3

        def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True):
            ids = [0] + [4 + (ord(ch) - ord("A")) for ch in text] + [2]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    class _MockOut:
        def __init__(self, logits):
            self.logits = logits

    class _MockModel:
        def eval(self):
            return self

        def to(self, _dev):
            return self

        def __call__(self, input_ids):
            b, l_tok = input_ids.shape
            logits = torch.zeros((b, l_tok, 33), dtype=torch.float32)
            for row in range(b):
                for pos in range(l_tok):
                    val = int(input_ids[row, pos].item())
                    logits[row, pos, (val + pos) % 33] = 2.0
            return _MockOut(logits)

    seqs = ["A" * 10, "ETFSDLWKLLPEN" * 5]  # 10 and 65 (> default chunk 64)
    tok, mod = _MockTok(), _MockModel()
    chunked = score_sequences_esm2_pll(seqs, device="cpu", max_masked_batch=16, tokenizer=tok, model=mod)
    unchunked = score_sequences_esm2_pll(seqs, device="cpu", max_masked_batch=1000, tokenizer=tok, model=mod)
    assert chunked == unchunked


def test_cysteine_is_excluded_when_disallowed() -> None:
    for cand in run_biophysical_motif_mcmc(length=14, secondary_mode="alpha_helix",
                                           disallow_cysteine=True, num_candidates=15,
                                           mcmc_steps=50, seed=13):
        assert "C" not in cand["sequence"]


def test_mcmc_is_deterministic_for_a_given_seed() -> None:
    kw = dict(seed_sequence="ETFSDLWKLLPEN", fixed_positions_1based=[3, 7, 10],
              secondary_mode="alpha_helix", num_candidates=10, mcmc_steps=40, seed=99)
    a = [c["sequence"] for c in run_biophysical_motif_mcmc(**kw)]
    b = [c["sequence"] for c in run_biophysical_motif_mcmc(**kw)]
    assert a == b


# ---------------------------------------------------------------------------
# Prep & CLI guards (including D2 MSE HETATM handling)
# ---------------------------------------------------------------------------

def test_mse_hetatm_preserved_while_nonpolymer_ligand_excluded(tmp_path: Path) -> None:
    lines = [
        _format_pdb_atom_line("ATOM", 1, "N", "ALA", "A", 1, "", 0.0, 0.0, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("ATOM", 2, "CA", "ALA", "A", 1, "", 1.4, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("HETATM", 3, "N", "MSE", "A", 2, "", 2.4, 0.0, 0.0, 1.0, 0.0, "N"),
        _format_pdb_atom_line("HETATM", 4, "CA", "MSE", "A", 2, "", 3.8, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("ATOM", 5, "CA", "GLY", "A", 3, "", 5.2, 0.0, 0.0, 1.0, 0.0, "C"),
        _format_pdb_atom_line("HETATM", 6, "CA", "BEN", "A", 99, "", 10.0, 0.0, 0.0, 1.0, 0.0, "C"),
        "TER",
        _format_pdb_atom_line("ATOM", 7, "CA", "LEU", "B", 1, "", 3.8, 3.0, 0.0, 1.0, 0.0, "C"),
        "TER",
        "END",
    ]
    pdb = tmp_path / "mse.pdb"
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chains = extract_chain_residues(pdb)
    assert chains["A"]["sequence"] == "AMG"

    split = split_receptor_and_binder(pdb, tmp_path / "out", "mse", ["A"], "B")
    rec_text = split["receptor_pdb"].read_text(encoding="utf-8")
    assert "MSE" in rec_text and "BEN" not in rec_text
    assert all(not ln.startswith("HETATM") for ln in rec_text.splitlines())


def test_prep_and_cli_reject_overlap_and_missing_local_pdb(tmp_path: Path) -> None:
    pdb = tmp_path / "tiny.pdb"
    pdb.write_text(
        _format_pdb_atom_line("ATOM", 1, "CA", "ALA", "A", 1, "", 0.0, 0.0, 0.0, 1.0, 0.0, "C") + "\nEND\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not overlap"):
        split_receptor_and_binder(pdb, tmp_path / "o1", "tiny", ["A"], "A")
    with pytest.raises(ValueError, match="must not overlap"):
        detect_interface_contacts(pdb, ["A"], "A")
    with pytest.raises(FileNotFoundError, match="PDB file not found"):
        cli_main(["inspect-interface", "--pdb", "missing_file.pdb", "--out", str(tmp_path / "o2")])


def test_plotting_tolerates_a_frame_without_moment_columns(tmp_path: Path) -> None:
    """The Uversky figure previously raised AttributeError on a frame lacking both muH columns."""
    df = pd.DataFrame({"mean_norm_hydropathy": [0.4, 0.5], "mean_abs_charge": [0.2, 0.3]})
    assert plot_uversky_phase_diagram(df, tmp_path, "NoMu").is_file()


def test_uversky_axis_limits_contain_every_point() -> None:
    """Fixed axis limits silently dropped highly charged designs off the figure."""
    x = np.array([0.42, 0.10, 0.95])
    y = np.array([0.25, 0.92, 0.05])
    x_lo, x_hi, y_lo, y_hi = uversky_axis_limits(x, y)
    assert x_lo <= x.min() and x_hi >= x.max()
    assert y_lo <= y.min() and y_hi >= y.max()
    assert y_hi > 0.65, "window must grow past the default for a highly charged peptide"
    dx_lo, dx_hi, _, dy_hi = uversky_axis_limits(np.array([0.5]), np.array([0.2]))
    assert (dx_lo, dx_hi, dy_hi) == (0.15, 0.85, 0.65)
    assert uversky_axis_limits(np.array([]), np.array([])) == (0.15, 0.85, 0.0, 0.65)
