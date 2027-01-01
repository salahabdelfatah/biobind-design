"""Multi-objective Pareto ranking, novelty gating, and greedy diversity selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from biobind_design.biophysics import profile_peptide_sequence
from biobind_design.config import DesignJobConfig


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def sequence_identity(seq_a: str, seq_b: str) -> float:
    """Return fractional sequence identity in [0, 1] (positional for equal length)."""
    a = seq_a.strip().upper()
    b = seq_b.strip().upper()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x == y) / len(a)
    dist = _levenshtein_distance(a, b)
    return max(0.0, 1.0 - dist / max(len(a), len(b)))


def count_mutations(seq: str, wt_seq: str) -> int:
    """Return substitution count (equal length) or Levenshtein edit distance vs. WT."""
    a = seq.strip().upper()
    b = wt_seq.strip().upper()
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y)
    return _levenshtein_distance(a, b)


def compute_pareto_tiers(values_maximize: np.ndarray) -> list[int]:
    """Assign non-dominated Pareto front tiers (1 = best front) assuming maximization."""
    arr = np.asarray(values_maximize, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return []
    # A NaN makes every >= comparison False, so a single NaN row would make the whole set appear
    # mutually non-dominated and collapse silently into tier 1. Treat non-finite objectives as
    # worst-possible instead, which is the honest reading of "this objective is unavailable".
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=-np.inf, posinf=np.finfo(np.float64).max, neginf=-np.inf)
        arr = np.where(np.isneginf(arr), np.finfo(np.float64).min, arr)
    n = arr.shape[0]
    tiers = np.zeros(n, dtype=int)
    remaining = np.arange(n)
    tier = 1
    chunk_size = 512
    while remaining.size > 0:
        sub = arr[remaining]
        m = sub.shape[0]
        if m <= 1000:
            dominated = np.any(
                np.all(sub[None, :, :] >= sub[:, None, :], axis=2)
                & np.any(sub[None, :, :] > sub[:, None, :], axis=2),
                axis=1,
            )
        else:
            dominated = np.zeros(m, dtype=bool)
            for lo in range(0, m, chunk_size):
                hi = min(lo + chunk_size, m)
                chunk = sub[lo:hi]
                dominated[lo:hi] = np.any(
                    np.all(sub[None, :, :] >= chunk[:, None, :], axis=2)
                    & np.any(sub[None, :, :] > chunk[:, None, :], axis=2),
                    axis=1,
                )
        front_mask = ~dominated
        if not np.any(front_mask):
            tiers[remaining] = tier
            break
        tiers[remaining[front_mask]] = tier
        remaining = remaining[~front_mask]
        tier += 1
    return tiers.tolist()


def _zscore_norm(series: pd.Series, missing_penalty: bool = False) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.any():
        return np.zeros(len(vals), dtype=np.float64)
    mean = float(np.mean(vals[finite]))
    sd = float(np.std(vals[finite]))
    out = np.zeros(len(vals), dtype=np.float64)
    if sd > 1e-8:
        out[finite] = (vals[finite] - mean) / sd
    if missing_penalty and not finite.all():
        out[~finite] = float(np.min(out[finite])) - 1.0
    return out


_MIN_BETTER_METRICS = ("mpnn_score", "mpnn_global_score", "esm2_perplexity")
_MAX_BETTER_METRICS = ("esm2_pll_mean", "mcmc_objective", "mpnn_seq_recovery")


def _merge_candidate_records(prev: dict[str, Any], raw: dict[str, Any], seq: str) -> dict[str, Any]:
    """Merge duplicate sequence records without overwriting valid scores with `None`."""
    merged = dict(prev)
    # Determine whether `raw` improves the primary available score so ID/temp follow the best record.
    improves_primary = False
    new_mpnn, old_mpnn = raw.get("mpnn_score"), prev.get("mpnn_score")
    new_pll, old_pll = raw.get("esm2_pll_mean"), prev.get("esm2_pll_mean")
    new_mcmc, old_mcmc = raw.get("mcmc_objective"), prev.get("mcmc_objective")
    if new_mpnn is not None and (old_mpnn is None or float(new_mpnn) < float(old_mpnn)):
        improves_primary = True
    elif old_mpnn is None and new_mpnn is None:
        if new_pll is not None and (old_pll is None or float(new_pll) > float(old_pll)):
            improves_primary = True
        elif old_pll is None and new_pll is None:
            if new_mcmc is not None and (old_mcmc is None or float(new_mcmc) > float(old_mcmc)):
                improves_primary = True

    for k, v in raw.items():
        if v is None:
            continue
        old_v = merged.get(k)
        if k in _MIN_BETTER_METRICS:
            merged[k] = v if old_v is None else (v if float(v) < float(old_v) else old_v)
        elif k in _MAX_BETTER_METRICS:
            merged[k] = v if old_v is None else (v if float(v) > float(old_v) else old_v)
        elif old_v is None or improves_primary:
            merged[k] = v
    merged["sequence"] = seq
    return merged


def rank_and_triage_candidates(
    candidates: list[dict[str, Any]],
    cfg: DesignJobConfig,
    wt_sequence: str | None = None,
) -> pd.DataFrame:
    """Profile, deduplicate, triage, Pareto-rank, and diversity-select designed peptides."""
    if not candidates:
        return pd.DataFrame()

    tr = cfg.triage
    wt_clean = wt_sequence.strip().upper() if wt_sequence else None

    # Deduplicate sequences keeping the best scored record per sequence
    dedup: dict[str, dict[str, Any]] = {}
    for raw in candidates:
        seq = str(raw.get("sequence", "")).strip().upper()
        if not seq:
            continue
        prev = dedup.get(seq)
        if prev is None:
            dedup[seq] = dict(raw, sequence=seq)
        else:
            dedup[seq] = _merge_candidate_records(prev, raw, seq)

    rows: list[dict[str, Any]] = []
    for cand in dedup.values():
        seq = cand["sequence"]
        prof = profile_peptide_sequence(
            seq,
            ph=tr.ph,
            secondary_mode=cfg.secondary_mode,
            disallow_cysteine=tr.disallow_cysteine,
            max_liabilities=tr.max_liabilities,
            min_gravy=tr.min_gravy,
            max_gravy=tr.max_gravy,
        )
        row: dict[str, Any] = {
            "candidate_id": cand.get("candidate_id", ""),
            "engine": cand.get("engine", cfg.engine),
            "sampling_temp": cand.get("sampling_temp"),
            "mpnn_score": cand.get("mpnn_score"),
            "mpnn_global_score": cand.get("mpnn_global_score"),
            "mpnn_seq_recovery": cand.get("mpnn_seq_recovery"),
            "esm2_pll_mean": cand.get("esm2_pll_mean"),
            "esm2_perplexity": cand.get("esm2_perplexity"),
            "mcmc_objective": cand.get("mcmc_objective"),
            **prof,
        }
        if wt_clean:
            muts = count_mutations(seq, wt_clean)
            ident = sequence_identity(seq, wt_clean)
            row["mutations_vs_wt"] = int(muts)
            row["seq_identity_wt"] = round(float(ident), 4)
            novelty_ok = (muts >= tr.min_mutations_vs_wt) and (ident <= tr.max_identity_vs_wt)
        else:
            row["mutations_vs_wt"] = None
            row["seq_identity_wt"] = None
            novelty_ok = True

        charge_ok = tr.min_net_charge <= float(prof["net_charge"]) <= tr.max_net_charge
        mu_metric = float(prof["mu_h_win11"]) if cfg.secondary_mode == "disordered_lea" else float(prof["mu_h"])
        mu_ok = mu_metric >= tr.min_mu_h
        dev_ok = bool(prof["passes_developability"])

        fail_reasons: list[str] = []
        if not dev_ok:
            fail_reasons.append(f"dev({prof['liability_flags'] or 'fail'})")
        if not charge_ok:
            fail_reasons.append(f"charge({prof['net_charge']:.2f})")
        if not mu_ok:
            fail_reasons.append(f"muH({mu_metric:.2f})")
        if not novelty_ok:
            fail_reasons.append("novelty")

        row["passes_triage"] = bool(dev_ok and charge_ok and mu_ok and novelty_ok)
        row["triage_fail_reasons"] = ";".join(fail_reasons)
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Unified biophysical score tailored to secondary_mode
    mu_col = "mu_h_win11" if cfg.secondary_mode == "disordered_lea" else "mu_h"
    bio_raw = (
        1.4 * _zscore_norm(df[mu_col])
        + 0.8 * _zscore_norm(df["helicity_score"])
        + 0.4 * _zscore_norm(df["n_helical_salt_bridges"])
        - 0.7 * df["n_liabilities"].to_numpy(dtype=np.float64)
    )
    if cfg.secondary_mode == "disordered_lea":
        bio_raw += 0.9 * _zscore_norm(df["uversky_gap"]) + 0.6 * _zscore_norm(df["aekq_fraction"])
    df["biophysical_score"] = np.round(bio_raw, 4)

    # Unified AI fitness score (higher is better) combining available AI engines.
    # Missing values are penalized below the lowest scored candidate so unscored rows never
    # receive the population mean (0.0) ahead of genuinely scored bottom-half designs.
    ai_terms: list[np.ndarray] = []
    if df["esm2_pll_mean"].notna().any():
        ai_terms.append(_zscore_norm(df["esm2_pll_mean"], missing_penalty=True))
    if df["mpnn_score"].notna().any():
        # ProteinMPNN negative log-likelihood: lower is better => negate real scores, keep penalty low
        mpnn_vals = pd.to_numeric(df["mpnn_score"], errors="coerce").to_numpy(dtype=np.float64)
        ai_terms.append(_zscore_norm(pd.Series(-mpnn_vals, index=df.index), missing_penalty=True))
    if ai_terms:
        ai_score = np.mean(np.vstack(ai_terms), axis=0)
    elif df["mcmc_objective"].notna().any():
        ai_score = _zscore_norm(df["mcmc_objective"], missing_penalty=True)
    else:
        ai_score = bio_raw.copy()
    df["ai_fitness_score"] = np.round(ai_score, 4)

    # Pareto ranking across (ai_fitness_score, biophysical_score, -n_liabilities)
    pareto_mat = np.column_stack(
        [
            df["ai_fitness_score"].to_numpy(dtype=np.float64),
            df["biophysical_score"].to_numpy(dtype=np.float64),
            -df["n_liabilities"].to_numpy(dtype=np.float64),
        ]
    )
    df["pareto_tier"] = compute_pareto_tiers(pareto_mat)
    df["composite_score"] = np.round(0.55 * df["ai_fitness_score"] + 0.45 * df["biophysical_score"], 4)

    # Sort passing candidates first, then Pareto tier, then composite score
    df = df.sort_values(
        by=["passes_triage", "pareto_tier", "composite_score"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    # Greedy diversity selection for handoff into biobind-dock
    selected: list[str] = []
    selected_flags = [False] * len(df)
    pool_idx = [i for i in range(len(df)) if bool(df.loc[i, "passes_triage"])]
    if not pool_idx:
        pool_idx = list(range(len(df)))

    for i in pool_idx:
        if len(selected) >= tr.top_k_export:
            break
        seq = str(df.loc[i, "sequence"])
        if all((1.0 - sequence_identity(seq, s_prev)) >= tr.min_pairwise_divergence for s_prev in selected):
            selected.append(seq)
            selected_flags[i] = True

    # Backfill if strict divergence yielded fewer than top_k_export passing candidates
    if len(selected) < tr.top_k_export:
        for i in pool_idx:
            if len(selected) >= tr.top_k_export:
                break
            if not selected_flags[i]:
                selected.append(str(df.loc[i, "sequence"]))
                selected_flags[i] = True

    df["selected_for_handoff"] = selected_flags
    return df
