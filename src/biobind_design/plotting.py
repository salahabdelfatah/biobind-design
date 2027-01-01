"""Publication-grade 300-DPI figures for biobind-design (helical wheel, Pareto, conservation, Uversky)."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import matplotlib

if not os.environ.get("MPLBACKEND") and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Patch

from biobind_design.biophysics import compute_hydrophobic_moment
from biobind_design.config import STANDARD_AA

HYDROPHOBIC_AA = set("FILMVWY")
POSITIVE_AA = set("KRH")
NEGATIVE_AA = set("DE")
POLAR_AA = set("STNQC")

# Helical-wheel layout constants (exported so regression tests inspect real layout geometry).
WHEEL_NODE_R = 0.125
WHEEL_BASE_R = 0.92
WHEEL_RING_STEP = 0.40  # > 2 * WHEEL_NODE_R + WHEEL_MIN_GAP, so concentric rings cannot touch
WHEEL_MIN_GAP = 0.05


def _aa_wheel_color(aa: str) -> tuple[str, str]:
    a = aa.upper()
    if a in POSITIVE_AA:
        return "#2563EB", "white"
    if a in NEGATIVE_AA:
        return "#DC2626", "white"
    if a in HYDROPHOBIC_AA:
        return "#F59E0B", "#0F172A"
    if a in POLAR_AA:
        return "#0D9488", "white"
    return "#CBD5E1", "#0F172A"


def wheel_period(angle_deg: float) -> int:
    """Return how many residues a helical-wheel projection shows before angles repeat exactly.

    A wheel places residue `i` at `i * angle_deg`. Those angles are periodic mod 360, so only
    `360 / gcd(angle_deg, 360)` distinct spokes exist: 18 for the 100 deg alpha-helix wheel and
    just 9 for the 160 deg beta-strand wheel. Residues beyond one period must be drawn on an
    outer ring or they land exactly on top of earlier ones. Angles are compared in centidegrees
    so non-repeating values (e.g. 102.86 deg) correctly yield a period larger than any peptide.
    """
    return 36000 // math.gcd(int(round(angle_deg * 100)) % 36000 or 36000, 36000)


def compute_wheel_coords(n: int, angle_deg: float) -> tuple[list[tuple[float, float]], list[float]]:
    """Place `n` helical-wheel residues onto non-overlapping concentric rings.

    Residue `i` starts at ring `i // wheel_period(angle_deg)` and advances to the smallest outer
    ring whose previously placed centers are all at least `2 * WHEEL_NODE_R + WHEEL_MIN_GAP` away.
    For commensurable angles (100° -> 18 spokes, 160° -> 9 spokes) this matches `i // period`;
    for non-repeating angles (e.g. 102.86°) it also prevents near-wrapped spoke collisions.
    """
    if n <= 0:
        return [], [WHEEL_BASE_R]
    period = wheel_period(angle_deg)
    min_center_dist = 2.0 * WHEEL_NODE_R + WHEEL_MIN_GAP
    rad_step = math.radians(angle_deg)
    coords: list[tuple[float, float]] = []
    max_ring = 0
    for i in range(n):
        ang = i * rad_step
        k = i // period
        while True:
            r = WHEEL_BASE_R + WHEEL_RING_STEP * k
            cx = r * math.cos(ang)
            cy = r * math.sin(ang)
            if all(math.hypot(cx - px, cy - py) >= min_center_dist for px, py in coords):
                coords.append((cx, cy))
                max_ring = max(max_ring, k)
                break
            k += 1
    ring_radii = [WHEEL_BASE_R + WHEEL_RING_STEP * k for k in range(max_ring + 1)]
    return coords, ring_radii


def plot_helical_wheel(
    sequence: str,
    out_dir: str | Path,
    job_name: str,
    angle_deg: float = 100.0,
    title_tag: str | None = None,
    stem: str | None = None,
) -> Path:
    """Plot a crisp amphipathic helical wheel projection with the hydrophobic moment vector <muH>."""
    seq = sequence.strip().upper()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem or f'{job_name}_helical_wheel'}.png"

    fig, ax = plt.subplots(figsize=(7.0, 7.0), facecolor="white")
    ax.set_aspect("equal")
    ax.axis("off")

    n = len(seq)
    if n == 0:
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.text(0.0, 0.0, "Empty sequence", ha="center", va="center", fontsize=12)
        fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        return out

    period = wheel_period(angle_deg)
    coords, ring_radius = compute_wheel_coords(n, angle_deg)
    n_rings = len(ring_radius)
    lim = ring_radius[-1] + WHEEL_NODE_R + 0.13
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    for k, r in enumerate(ring_radius):
        ax.add_patch(
            Circle((0.0, 0.0), r, facecolor="none", edgecolor="#CBD5E1" if k == 0 else "#E2E8F0",
                   lw=1.2 if k == 0 else 1.0, ls="--" if k == 0 else ":", zorder=1)
        )

    # Sequential backbone trace
    for i in range(n - 1):
        ax.plot(
            [coords[i][0], coords[i + 1][0]],
            [coords[i][1], coords[i + 1][1]],
            color="#94A3B8", lw=1.1, alpha=0.75, zorder=2,
        )

    # Residue nodes
    for i, aa in enumerate(seq):
        x, y = coords[i]
        fc, tc = _aa_wheel_color(aa)
        ax.add_patch(Circle((x, y), WHEEL_NODE_R, facecolor=fc, edgecolor="#0F172A", lw=0.9, zorder=4))
        ax.text(x, y + 0.028, aa, fontsize=8.4, fontweight="bold", color=tc, ha="center", va="center", zorder=5)
        ax.text(x, y - 0.060, str(i + 1), fontsize=5.8, color=tc, ha="center", va="center", zorder=5)

    # Hydrophobic moment arrow <muH>
    mu_h, mu_rad = compute_hydrophobic_moment(seq, angle_deg=angle_deg)
    arrow_len = min(WHEEL_BASE_R - 2 * WHEEL_NODE_R, max(0.18, mu_h * 0.95))
    ax.annotate(
        "",
        xy=(arrow_len * math.cos(mu_rad), arrow_len * math.sin(mu_rad)),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color="#0F172A", lw=2.6),
        zorder=6,
    )
    ax.add_patch(Circle((0.0, 0.0), 0.04, facecolor="#0F172A", zorder=7))
    # Anchored to the axes corner, so it can never sit under the moment arrow or a residue node.
    ring_note = f"\n{n_rings} rings x {period} spokes" if n_rings > 1 else ""
    ax.text(
        0.015, 0.985, f"\u27e8\u03bcH\u27e9 = {mu_h:.3f}{ring_note}",
        fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", lw=0.8),
        zorder=8,
    )

    title = f"{job_name} | Helical Wheel Projection ({angle_deg:.0f}\u00b0)"
    if title_tag:
        title = f"{title}\n{title_tag}"
    ax.set_title(title, fontsize=11.4, fontweight="bold", pad=12, color="#0F172A")

    legend_handles = [
        Patch(facecolor="#F59E0B", edgecolor="#0F172A", lw=0.8, label="Hydrophobic (F,I,L,M,V,W,Y)"),
        Patch(facecolor="#2563EB", edgecolor="#0F172A", lw=0.8, label="Basic (K,R,H)"),
        Patch(facecolor="#DC2626", edgecolor="#0F172A", lw=0.8, label="Acidic (D,E)"),
        Patch(facecolor="#0D9488", edgecolor="#0F172A", lw=0.8, label="Polar (S,T,N,Q,C)"),
        Patch(facecolor="#CBD5E1", edgecolor="#0F172A", lw=0.8, label="Small / Turn (A,G,P)"),
    ]
    ax.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.015),
        ncol=3, frameon=False, fontsize=7.6,
    )

    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out


def plot_pareto_design_landscape(
    df: pd.DataFrame,
    out_dir: str | Path,
    job_name: str,
    stem: str | None = None,
) -> Path:
    """Plot AI fitness vs. biophysical score highlighting Pareto Tier 1 and handoff picks."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem or f'{job_name}_pareto_landscape'}.png"

    fig, ax = plt.subplots(figsize=(8.0, 5.4), facecolor="white")
    if df.empty:
        ax.text(0.5, 0.5, "No designed candidates to plot.", ha="center", va="center", transform=ax.transAxes)
        fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return out

    x = pd.to_numeric(df["ai_fitness_score"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["biophysical_score"], errors="coerce").to_numpy(dtype=float)
    passed = df["passes_triage"].astype(bool).to_numpy()
    tier1 = (pd.to_numeric(df["pareto_tier"], errors="coerce").fillna(99).to_numpy() == 1)
    selected = df["selected_for_handoff"].astype(bool).to_numpy() if "selected_for_handoff" in df.columns else np.zeros(len(df), dtype=bool)

    if (~passed).any():
        ax.scatter(x[~passed], y[~passed], s=42, color="#CBD5E1", edgecolor="#64748B", lw=0.6, alpha=0.8, label="Filtered (Triage Fail)")
    pass_non_t1 = passed & ~tier1
    if pass_non_t1.any():
        ax.scatter(x[pass_non_t1], y[pass_non_t1], s=55, color="#3B82F6", edgecolor="#1E3A8A", lw=0.7, alpha=0.85, label="Passing Triage")
    pass_t1 = passed & tier1
    if pass_t1.any():
        px, py = x[pass_t1], y[pass_t1]
        ax.scatter(px, py, s=85, color="#009E73", edgecolor="#064E3B", lw=0.9, alpha=0.95, label="Pareto Front (Tier 1)")
        # Draw the 2D upper-right non-dominated envelope so 3D Tier-1 fronts never zig-zag in 2D.
        order_desc = np.lexsort((-py, -px))
        env_x: list[float] = []
        env_y: list[float] = []
        best_y = -np.inf
        for idx in order_desc:
            if np.isfinite(px[idx]) and np.isfinite(py[idx]) and py[idx] > best_y:
                env_x.append(float(px[idx]))
                env_y.append(float(py[idx]))
                best_y = float(py[idx])
        if len(env_x) >= 2:
            ax.plot(env_x[::-1], env_y[::-1], color="#009E73", lw=1.4, ls="--", alpha=0.7, zorder=1)
    if selected.any():
        ax.scatter(x[selected], y[selected], s=140, marker="*", color="#F59E0B", edgecolor="#78350F", lw=0.9, zorder=5, label="Exported → biobind-dock")

    ax.set_xlabel("AI Sequence Fitness Score (z-normalized; higher is better)", fontsize=9.8, color="#1E293B")
    ax.set_ylabel("Biophysical & Developability Score (higher is better)", fontsize=9.8, color="#1E293B")
    ax.set_title(f"{job_name} | Multi-Objective Design Pareto Landscape", fontsize=12.0, fontweight="bold", pad=10, color="#0F172A")
    ax.grid(True, linestyle=":", alpha=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, loc="best")

    fig.tight_layout()
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def position_information_bits(sequences: list[str]) -> tuple[list[float], list[str]]:
    """Per-position Shannon information content (bits) and the consensus residue.

    Applies the Schneider & Stephens (1990) small-sample correction
    `e_n = (|A| - 1) / (2 ln2 * n)`. Without it, entropy estimated from `n` sequences cannot
    exceed log2(n), so information content carries a floor of `log2(20) - log2(n)` bits and even
    a fully random position reads as partly conserved. Values are clipped at zero.
    """
    seqs = [s.strip().upper() for s in sequences if s and s.strip()]
    if not seqs:
        return [], []
    eff_len = min(len(s) for s in seqs)
    n_seqs = len(seqs)
    s_size = len(STANDARD_AA)
    max_bits = math.log2(s_size)
    if n_seqs <= 100:
        # Exact binomial expected sample entropy under uniform draws over |A| = 20 prevents
        # the asymptotic approximation (|A|-1)/(2*ln2*n) from exceeding log2(20) for n <= 3.
        p = 1.0 / s_size
        log_p = math.log(p)
        log_q = math.log(1.0 - p)
        exp_entropy = 0.0
        log_n_fact = math.lgamma(n_seqs + 1)
        for k in range(1, n_seqs + 1):
            pmf = math.exp(
                log_n_fact - math.lgamma(k + 1) - math.lgamma(n_seqs - k + 1)
                + k * log_p + (n_seqs - k) * log_q
            )
            frac = k / n_seqs
            exp_entropy -= s_size * pmf * frac * math.log2(frac)
        e_n = max(0.0, max_bits - exp_entropy)
    else:
        e_n = (s_size - 1) / (2.0 * math.log(2) * n_seqs)
    bits_out: list[float] = []
    top_out: list[str] = []
    for pos in range(eff_len):
        counts: dict[str, int] = {}
        for s in seqs:
            counts[s[pos]] = counts.get(s[pos], 0) + 1
        total = sum(counts.values())
        entropy = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
        bits_out.append(max(0.0, max_bits - entropy - e_n))
        top_out.append(max(counts.items(), key=lambda kv: kv[1])[0])
    return bits_out, top_out


def plot_sequence_conservation_profile(
    sequences: list[str],
    out_dir: str | Path,
    job_name: str,
    wt_sequence: str | None = None,
    stem: str | None = None,
) -> Path:
    """Plot per-position Shannon information content and dominant designed amino acid."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem or f'{job_name}_sequence_conservation'}.png"

    fig, ax = plt.subplots(figsize=(9.2, 4.6), facecolor="white")
    clean = [s.strip().upper() for s in sequences if s and s.strip()]
    if not clean:
        ax.text(0.5, 0.5, "No sequences provided.", ha="center", va="center", transform=ax.transAxes)
        fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return out

    max_len = max(len(s) for s in clean)
    eq_seqs = [s for s in clean if len(s) == max_len] or clean
    eff_len = min(len(s) for s in eq_seqs)

    info_bits, top_aas = position_information_bits(eq_seqs)
    colors = [_aa_wheel_color(aa)[0] for aa in top_aas]

    xs = np.arange(1, eff_len + 1)
    ax.bar(xs, info_bits, color=colors, edgecolor="#0F172A", linewidth=0.6, alpha=0.92, zorder=3)
    for x_i, b_val, aa in zip(xs, info_bits, top_aas):
        ax.text(x_i, b_val + 0.08, aa, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")

    if wt_sequence and len(wt_sequence.strip()) == eff_len:
        x_labels = [f"{wt_sequence.strip().upper()[i]}{i + 1}" for i in range(eff_len)]
    else:
        x_labels = [str(i + 1) for i in range(eff_len)]

    ax.set_xticks(xs)
    ax.set_xticklabels(
        x_labels,
        fontsize=7.8 if eff_len <= 30 else 6.4,
        rotation=0 if eff_len <= 24 else 90,
    )
    ax.set_ylim(0.0, max(0.6, max(info_bits) if info_bits else 0.0) * 1.18 + 0.25)
    ax.set_ylabel("Information Content (bits, small-sample corrected)", fontsize=9.8, color="#1E293B")
    ax.set_xlabel("Binder Position (1-based; WT residue shown if available)", fontsize=9.6, color="#1E293B")
    ax.set_title(f"{job_name} | Designed Sequence Conservation & Consensus ({len(eq_seqs)} seqs)", fontsize=11.6, fontweight="bold", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def uversky_axis_limits(
    xh: np.ndarray, yq: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (x_lo, x_hi, y_lo, y_hi) guaranteed to contain every plotted peptide.

    The default window (<H> 0.15-0.85, <R> 0-0.65) covers typical globular proteins, but a
    strongly charged designed peptide can sit above <R> = 0.65. Clipping it away would read, on a
    phase diagram, as the peptide having been classified rather than hidden.
    """
    x_lo, x_hi, y_lo, y_hi = 0.15, 0.85, 0.0, 0.65
    fx = np.asarray(xh, dtype=float)
    fy = np.asarray(yq, dtype=float)
    fx = fx[np.isfinite(fx)]
    fy = fy[np.isfinite(fy)]
    if fx.size:
        x_lo = min(x_lo, float(fx.min()) - 0.05)
        x_hi = max(x_hi, float(fx.max()) + 0.05)
    if fy.size:
        y_hi = max(y_hi, float(fy.max()) + 0.05)
        y_lo = min(y_lo, float(fy.min()) - 0.02)
    return x_lo, x_hi, y_lo, y_hi


def plot_uversky_phase_diagram(
    df: pd.DataFrame,
    out_dir: str | Path,
    job_name: str,
    stem: str | None = None,
) -> Path:
    """Plot Uversky Charge-Hydropathy (CH) phase diagram separating disordered/LEA vs. folded peptides."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{stem or f'{job_name}_uversky_phase'}.png"

    fig, ax = plt.subplots(figsize=(7.6, 5.4), facecolor="white")
    has_pts = (not df.empty) and ("mean_norm_hydropathy" in df.columns) and ("mean_abs_charge" in df.columns)
    if has_pts:
        plotted_x = pd.to_numeric(df["mean_norm_hydropathy"], errors="coerce").to_numpy(dtype=float)
        plotted_y = pd.to_numeric(df["mean_abs_charge"], errors="coerce").to_numpy(dtype=float)
    else:
        plotted_x = np.asarray([], dtype=float)
        plotted_y = np.asarray([], dtype=float)

    x_lo, x_hi, y_lo, y_hi = uversky_axis_limits(plotted_x, plotted_y)
    h_grid = np.linspace(x_lo, x_hi, 300)
    q_boundary = 2.785 * h_grid - 1.151
    q_clipped = np.clip(q_boundary, y_lo, y_hi)

    ax.fill_between(h_grid, q_clipped, y_hi, color="#E0F2FE", alpha=0.55, label="Disordered / Solubilizing (IDP/LEA)")
    ax.fill_between(h_grid, y_lo, q_clipped, color="#FEF3C7", alpha=0.45, label="Compact / Folded-Like")
    ax.plot(h_grid, q_boundary, color="#0F172A", lw=1.8, ls="--", label="Uversky Boundary ⟨R⟩ = 2.785⟨H⟩ − 1.151")

    if has_pts:
        if "mu_h_win11" in df.columns:
            mu_src = df["mu_h_win11"]
        elif "mu_h" in df.columns:
            mu_src = df["mu_h"]
        else:
            mu_src = pd.Series([0.0] * len(df), index=df.index)
        mu_vals = pd.to_numeric(mu_src, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        sc = ax.scatter(plotted_x, plotted_y, c=mu_vals, cmap="viridis", s=68, edgecolor="#0F172A", lw=0.6, alpha=0.92, zorder=4)
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Amphipathic Moment ⟨μH⟩", fontsize=8.8)

        if "selected_for_handoff" in df.columns:
            sel = df["selected_for_handoff"].astype(bool).to_numpy()
            if sel.any():
                ax.scatter(plotted_x[sel], plotted_y[sel], s=140, marker="*", facecolor="none", edgecolor="#D55E00", lw=1.5, zorder=5, label="Selected Candidates")

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Mean Normalized Kyte–Doolittle Hydropathy ⟨H⟩", fontsize=9.8, color="#1E293B")
    ax.set_ylabel("Mean Absolute Net Charge per Residue ⟨R⟩", fontsize=9.8, color="#1E293B")
    ax.set_title(f"{job_name} | Uversky Charge–Hydropathy Phase Diagram", fontsize=11.8, fontweight="bold", pad=10, color="#0F172A")
    ax.grid(True, linestyle=":", alpha=0.4, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, loc="upper left")

    fig.tight_layout()
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out
