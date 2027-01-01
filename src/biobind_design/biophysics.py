"""First-principles peptide biophysics, amphipathicity, Uversky IDP, and developability profiling."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Kyte & Doolittle (1982) hydropathy index
KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Eisenberg et al. (1984) normalized consensus hydrophobicity scale
EISENBERG_CONSENSUS: dict[str, float] = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

# Pace & Scholtz (1998) helix propensity scale (kcal/mol penalty relative to Ala = 0.0)
PACE_SCHOLTZ_HELIX_PENALTY: dict[str, float] = {
    "A": 0.00, "L": 0.21, "R": 0.21, "M": 0.24, "K": 0.26,
    "Q": 0.39, "E": 0.40, "I": 0.41, "W": 0.49, "S": 0.50,
    "Y": 0.53, "F": 0.54, "V": 0.61, "H": 0.61, "N": 0.65,
    "T": 0.66, "C": 0.68, "D": 0.69, "G": 1.00, "P": 3.16,
}

# Empirical beta-sheet propensity (normalized Chou-Fasman / Minor & Kim 1994 style scale in [0, 1])
# favoring V, I, Y, F, W, T, L, M, Q, C and penalizing strand breakers P, G, D, E.
MINOR_KIM_BETA_PROPENSITY: dict[str, float] = {
    "V": 1.00, "I": 0.93, "Y": 0.86, "F": 0.79, "W": 0.78,
    "T": 0.76, "C": 0.69, "L": 0.68, "Q": 0.56, "M": 0.54,
    "R": 0.44, "N": 0.41, "H": 0.40, "A": 0.36, "S": 0.33,
    "G": 0.25, "K": 0.25, "D": 0.14, "P": 0.12, "E": 0.04,
}

# Average (not monoisotopic) residue masses (Da); add 18.01528 Da for the H2O of intact termini
AA_MASS_DA: dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "Q": 128.1307, "E": 129.1155, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}

# Standard EMBOSS-like pKa values for Henderson-Hasselbalch charge calculation
PKA_NTERM = 8.6
PKA_CTERM = 3.6
PKA_POS = {"K": 10.5, "R": 12.5, "H": 6.0}
PKA_NEG = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1}

ALLOWED_SEQ_CHARS = set("ACDEFGHIKLMNPQRSTVWYX")
HYDROPHOBIC_PATCH_SET = set("FILMVWY")
ACIDIC_SET = set("DE")
BASIC_SET = set("KR")
LEA_FAVORED_SET = set("AEKQ")


def _clean_seq(seq: str) -> str:
    s = seq.strip().upper()
    if not s:
        raise ValueError("Peptide sequence must be non-empty.")
    bad = sorted(set(s) - ALLOWED_SEQ_CHARS)
    if bad:
        raise ValueError(
            f"Peptide sequence contains invalid characters {bad!r}; "
            "expected uppercase 1-letter amino acid codes (ACDEFGHIKLMNPQRSTVWYX)."
        )
    return s


def compute_net_charge(seq: str, ph: float = 7.4) -> float:
    """Compute net electrostatic charge at `ph` using Henderson-Hasselbalch equilibria."""
    s = _clean_seq(seq)
    q = 1.0 / (1.0 + 10.0 ** (ph - PKA_NTERM))
    q -= 1.0 / (1.0 + 10.0 ** (PKA_CTERM - ph))
    for aa in s:
        if aa in PKA_POS:
            q += 1.0 / (1.0 + 10.0 ** (ph - PKA_POS[aa]))
        elif aa in PKA_NEG:
            q -= 1.0 / (1.0 + 10.0 ** (PKA_NEG[aa] - ph))
    return float(q)


def compute_isoelectric_point(seq: str) -> float:
    """Solve pI where net charge equals 0 via 45-step bisection on [0.0, 14.0]."""
    s = _clean_seq(seq)
    lo, hi = 0.0, 14.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if compute_net_charge(s, ph=mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def compute_gravy(seq: str) -> float:
    """Compute Grand Average of Hydropathy (Kyte & Doolittle 1982)."""
    s = _clean_seq(seq)
    vals = [KYTE_DOOLITTLE.get(aa, 0.0) for aa in s]
    return float(np.mean(vals))


def compute_molecular_weight_da(seq: str) -> float:
    """Compute average molecular weight in Daltons including intact termini."""
    s = _clean_seq(seq)
    return float(sum(AA_MASS_DA.get(aa, 110.0) for aa in s) + 18.01528)


def compute_hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> tuple[float, float]:
    """Compute Eisenberg hydrophobic moment magnitude and vector angle (radians)."""
    s = _clean_seq(seq)
    n = len(s)
    rad_step = math.radians(angle_deg)
    sx = 0.0
    sy = 0.0
    for i, aa in enumerate(s):
        h = EISENBERG_CONSENSUS.get(aa, 0.0)
        ang = i * rad_step
        sx += h * math.cos(ang)
        sy += h * math.sin(ang)
    mu_h = math.hypot(sx, sy) / n
    return float(mu_h), float(math.atan2(sy, sx))


def compute_max_window_mu_h(seq: str, window: int = 11, angle_deg: float = 100.0) -> float:
    """Compute maximum sliding-window hydrophobic moment (ideal for 11-mer LEA amphipathic motifs)."""
    s = _clean_seq(seq)
    if len(s) <= window:
        return compute_hydrophobic_moment(s, angle_deg=angle_deg)[0]
    best = 0.0
    for start in range(len(s) - window + 1):
        val = compute_hydrophobic_moment(s[start : start + window], angle_deg=angle_deg)[0]
        best = max(best, val)
    return float(best)


def compute_helicity_and_salt_bridges(seq: str) -> dict[str, float | int]:
    """Score intrinsic α-helical propensity (Pace-Scholtz) and (i, i+3)/(i, i+4) salt-bridge pairs."""
    s = _clean_seq(seq)
    penalties = [PACE_SCHOLTZ_HELIX_PENALTY.get(aa, 0.5) for aa in s]
    mean_pen = float(np.mean(penalties))
    helicity_score = float(np.clip(1.0 - mean_pen / 1.2, 0.0, 1.0))

    n_salt = 0
    n_repul = 0
    n = len(s)
    for i in range(n):
        a = s[i]
        is_a_ac = a in ACIDIC_SET
        is_a_ba = a in BASIC_SET
        if not (is_a_ac or is_a_ba):
            continue
        for step in (3, 4):
            j = i + step
            if j >= n:
                continue
            b = s[j]
            is_b_ac = b in ACIDIC_SET
            is_b_ba = b in BASIC_SET
            if (is_a_ac and is_b_ba) or (is_a_ba and is_b_ac):
                n_salt += 1
            elif (is_a_ac and is_b_ac) or (is_a_ba and is_b_ba):
                n_repul += 1

    return {
        "helicity_score": helicity_score,
        "mean_helix_penalty": mean_pen,
        "n_helical_salt_bridges": n_salt,
        "n_charge_repulsions": n_repul,
    }


def compute_beta_strand_metrics(seq: str) -> dict[str, float | int]:
    """Score intrinsic β-sheet propensity and same-face (i, i+2) electrostatic pairs."""
    s = _clean_seq(seq)
    vals = [MINOR_KIM_BETA_PROPENSITY.get(aa, 0.35) for aa in s]
    beta_score = float(np.clip(np.mean(vals), 0.0, 1.0))

    n_ion_pairs = 0
    n_repul = 0
    for i in range(len(s) - 2):
        a, b = s[i], s[i + 2]
        is_a_ac, is_a_ba = a in ACIDIC_SET, a in BASIC_SET
        is_b_ac, is_b_ba = b in ACIDIC_SET, b in BASIC_SET
        if (is_a_ac and is_b_ba) or (is_a_ba and is_b_ac):
            n_ion_pairs += 1
        elif (is_a_ac and is_b_ac) or (is_a_ba and is_b_ba):
            n_repul += 1

    return {
        "beta_propensity_score": beta_score,
        "n_strand_ion_pairs": n_ion_pairs,
        "n_strand_charge_repulsions": n_repul,
    }


def compute_uversky_disorder_metrics(seq: str, ph: float = 7.4) -> dict[str, float | bool]:
    """Compute Uversky charge-hydropathy (CH) phase metrics for IDP / LEA characterization."""
    s = _clean_seq(seq)
    norm_h = [(KYTE_DOOLITTLE.get(aa, 0.0) + 4.5) / 9.0 for aa in s]
    mean_norm_h = float(np.mean(norm_h))
    mean_abs_q = abs(compute_net_charge(s, ph=ph)) / len(s)
    boundary = (mean_abs_q + 1.151) / 2.785
    gap = boundary - mean_norm_h
    return {
        "mean_norm_hydropathy": mean_norm_h,
        "mean_abs_charge": float(mean_abs_q),
        "uversky_boundary": float(boundary),
        "uversky_gap": float(gap),
        "is_intrinsically_disordered": bool(gap > 0.0),
    }


def assess_developability(
    seq: str,
    disallow_cysteine: bool = True,
    max_liabilities: int = 1,
    min_gravy: float = -2.5,
    max_gravy: float = 0.8,
) -> dict[str, Any]:
    """Flag common chemical, aggregation, and manufacturing peptide liabilities."""
    s = _clean_seq(seq)
    flags: list[str] = []

    if "X" in s:
        flags.append("unknown_residue")
    if disallow_cysteine and "C" in s:
        flags.append("unpaired_cys")
    if "M" in s:
        flags.append("oxidation_met")
    if "NG" in s or "NS" in s:
        flags.append("deamidation_motif")
    if "DG" in s or "DP" in s:
        flags.append("isomerization_cleavage")

    # 4+ consecutive strongly hydrophobic residues
    run_h = 0
    for aa in s:
        run_h = run_h + 1 if aa in HYDROPHOBIC_PATCH_SET else 0
        if run_h >= 4:
            flags.append("hydrophobic_patch_4")
            break

    # 4+ identical consecutive residues
    run_id = 1
    for i in range(1, len(s)):
        run_id = run_id + 1 if s[i] == s[i - 1] else 1
        if run_id >= 4:
            flags.append("homopolymer_4")
            break

    gravy = compute_gravy(s)
    if not (min_gravy <= gravy <= max_gravy):
        flags.append("gravy_out_of_range")

    n_liab = len(flags)
    hard_fail = (
        ("unknown_residue" in flags)
        or (disallow_cysteine and "unpaired_cys" in flags)
        or ("gravy_out_of_range" in flags)
    )
    passes = (not hard_fail) and (n_liab <= max_liabilities)
    return {
        "flags": flags,
        "n_liabilities": n_liab,
        "passes_developability": bool(passes),
    }


def profile_peptide_sequence(
    seq: str,
    ph: float = 7.4,
    secondary_mode: str = "alpha_helix",
    disallow_cysteine: bool = True,
    max_liabilities: int = 1,
    min_gravy: float = -2.5,
    max_gravy: float = 0.8,
    include_pi: bool = True,
) -> dict[str, Any]:
    """Compute a unified biophysical, amphipathicity, Uversky IDP, and developability profile.

    Set `include_pi=False` to skip the 45-step bisection isoelectric-point solve. This is used by
    the MCMC inner loop, whose objective never reads `pi`; the returned `pi` is then None.
    """
    s = _clean_seq(seq)
    angle_deg = 160.0 if secondary_mode == "beta_strand" else 100.0
    mu_h, mu_h_rad = compute_hydrophobic_moment(s, angle_deg=angle_deg)
    mu_h_win11 = compute_max_window_mu_h(s, window=min(11, len(s)), angle_deg=angle_deg)
    helix = compute_helicity_and_salt_bridges(s)
    beta = compute_beta_strand_metrics(s)
    uv = compute_uversky_disorder_metrics(s, ph=ph)
    dev = assess_developability(
        s,
        disallow_cysteine=disallow_cysteine,
        max_liabilities=max_liabilities,
        min_gravy=min_gravy,
        max_gravy=max_gravy,
    )
    aekq_frac = sum(1 for aa in s if aa in LEA_FAVORED_SET) / len(s)

    return {
        "sequence": s,
        "length": len(s),
        "mw_da": round(compute_molecular_weight_da(s), 2),
        "net_charge": round(compute_net_charge(s, ph=ph), 3),
        "pi": round(compute_isoelectric_point(s), 3) if include_pi else None,
        "gravy": round(compute_gravy(s), 3),
        "mu_h": round(mu_h, 4),
        "mu_h_angle_deg": round(math.degrees(mu_h_rad), 1),
        "mu_h_win11": round(mu_h_win11, 4),
        "helicity_score": round(float(helix["helicity_score"]), 4),
        "n_helical_salt_bridges": int(helix["n_helical_salt_bridges"]),
        "n_charge_repulsions": int(helix["n_charge_repulsions"]),
        "beta_propensity_score": round(float(beta["beta_propensity_score"]), 4),
        "n_strand_ion_pairs": int(beta["n_strand_ion_pairs"]),
        "n_strand_charge_repulsions": int(beta["n_strand_charge_repulsions"]),
        "mean_norm_hydropathy": round(float(uv["mean_norm_hydropathy"]), 4),
        "mean_abs_charge": round(float(uv["mean_abs_charge"]), 4),
        "uversky_boundary": round(float(uv["uversky_boundary"]), 4),
        "uversky_gap": round(float(uv["uversky_gap"]), 4),
        "is_intrinsically_disordered": bool(uv["is_intrinsically_disordered"]),
        "aekq_fraction": round(float(aekq_frac), 4),
        "n_liabilities": int(dev["n_liabilities"]),
        "liability_flags": ",".join(dev["flags"]),
        "passes_developability": bool(dev["passes_developability"]),
    }
