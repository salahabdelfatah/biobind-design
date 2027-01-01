"""Unit tests for first-principles peptide biophysics, Uversky IDP, and developability profiling."""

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


def test_charge_pi_gravy_and_mass() -> None:
    acidic = "EEEEEEE"
    basic = "KKKKKKK"
    assert compute_net_charge(acidic, ph=7.4) < -5.0
    assert compute_net_charge(basic, ph=7.4) > 5.0
    assert compute_isoelectric_point(acidic) < 4.5
    assert compute_isoelectric_point(basic) > 9.5
    assert compute_gravy("IIIIVVVV") > 3.5
    assert compute_gravy("RRRRKKKK") < -3.5
    assert compute_molecular_weight_da("AAA") > 220.0


def test_amphipathic_helix_has_high_moment_and_salt_bridges() -> None:
    # Classic amphipathic model peptide (KLAKLAK)2 vs scrambled hydrophilic control
    amphipathic = "KLAKLAKKLAKLAK"
    mu_h, _ = compute_hydrophobic_moment(amphipathic, angle_deg=100.0)
    assert mu_h > 0.45

    lea_like = "TAQAAKEKAAETAQAAKEKAAE"
    assert compute_max_window_mu_h(lea_like, window=11, angle_deg=100.0) > 0.25
    hx = compute_helicity_and_salt_bridges(lea_like)
    assert hx["helicity_score"] > 0.65
    assert hx["n_helical_salt_bridges"] >= 2


def test_uversky_separates_idp_from_hydrophobic_core() -> None:
    idp = compute_uversky_disorder_metrics("KEKEKEQAEKTAQAAKEKAAE")
    core = compute_uversky_disorder_metrics("LVIFLVIFVLAIFVLIAFVLA")
    assert idp["is_intrinsically_disordered"] is True
    assert idp["uversky_gap"] > 0.0
    assert core["is_intrinsically_disordered"] is False
    assert core["uversky_gap"] < 0.0


def test_developability_flags_liabilities_accurately() -> None:
    bad = assess_developability("ACMDGNGIIII", disallow_cysteine=True, max_liabilities=1)
    assert bad["passes_developability"] is False
    for expected in ("unpaired_cys", "oxidation_met", "deamidation_motif", "isomerization_cleavage", "hydrophobic_patch_4"):
        assert expected in bad["flags"]

    clean = profile_peptide_sequence("EAKLAEAKLREAKLA", secondary_mode="alpha_helix")
    assert clean["passes_developability"] is True
    assert clean["n_liabilities"] == 0
