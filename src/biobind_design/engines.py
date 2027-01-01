"""Multi-engine peptide design wrappers: ProteinMPNN, ESM-2 PLL/MCMC, Motif/LEA MCMC, and RFdiffusion."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from biobind_design.biophysics import profile_peptide_sequence
from biobind_design.config import STANDARD_AA
from biobind_design.prep import extract_chain_residues

# ---------------------------------------------------------------------------
# Engine 1: ProteinMPNN (pure-Python JSONL builders + runner + FASTA parser)
# ---------------------------------------------------------------------------

def _bb_list(res: dict[str, Any], atom_name: str) -> list[float]:
    pt = res.get("backbone", {}).get(atom_name)
    if pt is None:
        return [float("nan"), float("nan"), float("nan")]
    return [round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3)]


def prepare_proteinmpnn_jsonl(
    complex_pdb: str | Path,
    out_dir: str | Path,
    receptor_chains: list[str],
    binder_chain: str,
    fixed_positions_1based: list[int] | None = None,
) -> dict[str, Path]:
    """Generate ProteinMPNN JSONL inputs directly in pure Python (no shell helper scripts required)."""
    pdb_path = Path(complex_pdb).resolve()
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    name = pdb_path.stem

    chains = extract_chain_residues(pdb_path)
    ordered_chains = [binder_chain] + [c for c in receptor_chains if c != binder_chain]
    missing = [c for c in ordered_chains if c not in chains]
    if missing:
        raise ValueError(f"Chains {missing!r} not found in {pdb_path}; available: {sorted(chains.keys())}")

    parsed_entry: dict[str, Any] = {
        "name": name,
        "num_of_chains": len(ordered_chains),
    }
    seq_parts: list[str] = []
    for ch in ordered_chains:
        c_res = chains[ch]["residues"]
        c_seq = chains[ch]["sequence"]
        seq_parts.append(c_seq)
        parsed_entry[f"seq_chain_{ch}"] = c_seq
        parsed_entry[f"coords_chain_{ch}"] = {
            f"N_chain_{ch}": [_bb_list(r, "N") for r in c_res],
            f"CA_chain_{ch}": [_bb_list(r, "CA") for r in c_res],
            f"C_chain_{ch}": [_bb_list(r, "C") for r in c_res],
            f"O_chain_{ch}": [_bb_list(r, "O") for r in c_res],
        }
    parsed_entry["seq"] = "".join(seq_parts)

    parsed_path = odir / "parsed_pdbs.jsonl"
    assigned_path = odir / "assigned_pdbs.jsonl"
    fixed_path = odir / "fixed_pdbs.jsonl"

    parsed_path.write_text(json.dumps(parsed_entry, allow_nan=True) + "\n", encoding="utf-8")
    assigned_entry = {name: [[binder_chain], [c for c in receptor_chains if c != binder_chain]]}
    assigned_path.write_text(json.dumps(assigned_entry) + "\n", encoding="utf-8")

    b_len = len(chains[binder_chain]["residues"])
    valid_fixed = sorted({int(p) for p in (fixed_positions_1based or []) if 1 <= int(p) <= b_len})
    fixed_map = {ch: (valid_fixed if ch == binder_chain else []) for ch in ordered_chains}
    fixed_path.write_text(json.dumps({name: fixed_map}) + "\n", encoding="utf-8")

    return {
        "parsed_pdbs_jsonl": parsed_path,
        "assigned_pdbs_jsonl": assigned_path,
        "fixed_pdbs_jsonl": fixed_path,
    }


def proteinmpnn_omit_aas_arg(omit_aas: str | None) -> str:
    """Build the `--omit_AAs` value, always keeping ProteinMPNN's own default `X`.

    `protein_mpnn_run.py` declares `--omit_AAs type=list default='X'` and then uses
    `omit_AAs_list = args.omit_AAs` directly, so any value passed on the command line *replaces*
    the default rather than adding to it. Passing only "C" would therefore re-enable sampling of
    the unknown-residue token X into designed sequences.
    """
    cleaned = re.sub(r"[\s,]+", "", omit_aas or "").upper()
    allowed = set(STANDARD_AA) | {"X"}
    bad = sorted(set(cleaned) - allowed)
    if bad:
        raise ValueError(
            f"omit_aas contains invalid characters {bad!r}; allowed: {STANDARD_AA}X."
        )
    omitted = set(cleaned) | {"X"}
    if set(STANDARD_AA) <= omitted:
        raise ValueError("omit_aas cannot omit all 20 standard amino acids.")
    return "".join(sorted(omitted))


def _parse_kv_header(header: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("T", "sample", "score", "global_score", "seq_recovery", "id"):
        m = re.search(rf"\b{key}=([0-9eE.+-]+)", header)
        if m:
            val_s = m.group(1)
            out[key] = int(val_s) if key in {"sample", "id"} else float(val_s)
    return out


def parse_proteinmpnn_fasta(
    fasta_path: str | Path,
    binder_chain_index: int = 0,
    engine_label: str = "proteinmpnn",
) -> tuple[str | None, list[dict[str, Any]]]:
    """Parse a ProteinMPNN `seqs/*.fa` file returning `(wt_sequence, designed_candidates)`.

    Chain order verified against `dauparas/ProteinMPNN` (`protein_mpnn_run.py`): the emitted
    sequence is `_S_to_seq(S_sample, chain_M)`, i.e. the **designed (masked) chains only** -
    fixed receptor chains are absent entirely - split into `/`-separated blocks reordered by
    `np.argsort(masked_list)`, which sorts by chain letter. `prepare_proteinmpnn_jsonl` writes a
    single designed chain (the binder), so `binder_chain_index=0` selects it. With several
    designed chains the index is that chain's rank in the alphabetical order of designed chains.
    """
    lines = Path(fasta_path).read_text(encoding="utf-8", errors="replace").splitlines()
    records: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    cur_seq: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_hdr is not None:
                records.append((cur_hdr, "".join(cur_seq)))
            cur_hdr = s[1:]
            cur_seq = []
        else:
            cur_seq.append(s)
    if cur_hdr is not None:
        records.append((cur_hdr, "".join(cur_seq)))

    if not records:
        return None, []

    def _pick_chain(full_seq: str) -> str:
        parts = full_seq.split("/")
        if 0 <= binder_chain_index < len(parts):
            return parts[binder_chain_index].strip().upper()
        return parts[0].strip().upper()

    wt_seq = _pick_chain(records[0][1])
    candidates: list[dict[str, Any]] = []
    for idx, (hdr, seq_raw) in enumerate(records[1:], start=1):
        meta = _parse_kv_header(hdr)
        seq = _pick_chain(seq_raw)
        candidates.append(
            {
                "candidate_id": f"{engine_label}_{idx:03d}",
                "sequence": seq,
                "engine": engine_label,
                "sampling_temp": meta.get("T"),
                "mpnn_score": meta.get("score"),
                "mpnn_global_score": meta.get("global_score"),
                "mpnn_seq_recovery": meta.get("seq_recovery"),
            }
        )
    return wt_seq, candidates


def run_proteinmpnn_design(
    complex_pdb: str | Path,
    out_dir: str | Path,
    mpnn_repo_dir: str | Path,
    receptor_chains: list[str],
    binder_chain: str,
    fixed_positions_1based: list[int] | None = None,
    num_seq_per_target: int = 32,
    sampling_temps: tuple[float, ...] | list[float] = (0.1, 0.2),
    omit_aas: str = "C",
    seed: int = 37,
    python_bin: str | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Run official `protein_mpnn_run.py` on a cleaned complex PDB and parse generated peptides."""
    mpnn_script = (Path(mpnn_repo_dir).resolve() / "protein_mpnn_run.py")
    if not mpnn_script.is_file():
        raise FileNotFoundError(f"ProteinMPNN script not found: {mpnn_script}")

    odir = Path(out_dir).resolve()
    jsonls = prepare_proteinmpnn_jsonl(
        complex_pdb, odir / "jsonl", receptor_chains, binder_chain, fixed_positions_1based
    )
    temp_str = " ".join(f"{float(t):.3f}" for t in sampling_temps)
    cmd = [
        python_bin or sys.executable,
        str(mpnn_script),
        "--jsonl_path", str(jsonls["parsed_pdbs_jsonl"]),
        "--chain_id_jsonl", str(jsonls["assigned_pdbs_jsonl"]),
        "--fixed_positions_jsonl", str(jsonls["fixed_pdbs_jsonl"]),
        "--out_folder", str(odir),
        "--num_seq_per_target", str(int(num_seq_per_target)),
        "--sampling_temp", temp_str,
        "--seed", str(int(seed)),
        "--batch_size", "1",
    ]
    cmd.extend(["--omit_AAs", proteinmpnn_omit_aas_arg(omit_aas)])

    proc = subprocess.run(cmd, cwd=str(mpnn_script.parent), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ProteinMPNN failed (rc={proc.returncode}):\n"
            f"{(proc.stdout or '')[-800:]}\n{(proc.stderr or '')[-800:]}"
        )

    expected_fa = odir / "seqs" / f"{Path(complex_pdb).resolve().stem}.fa"
    if expected_fa.is_file():
        return parse_proteinmpnn_fasta(expected_fa, binder_chain_index=0)
    fa_files = sorted((odir / "seqs").glob("*.fa"))
    if not fa_files:
        raise RuntimeError(f"ProteinMPNN finished but wrote no FASTA files under {odir / 'seqs'}")
    return parse_proteinmpnn_fasta(fa_files[0], binder_chain_index=0)


# ---------------------------------------------------------------------------
# Engine 2: ESM-2 Masked Pseudo-Log-Likelihood (PLL) Scorer & MCMC Designer
# ---------------------------------------------------------------------------

def score_sequences_esm2_pll(
    sequences: list[str],
    model_name: str = "facebook/esm2_t12_35M_UR50D",
    context_prefix: str = "",
    device: str | None = None,
    scorer_fn: Any | None = None,
    max_masked_batch: int = 64,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> list[dict[str, float]]:
    """Compute per-residue mean masked pseudo-log-likelihood (PLL) and pseudo-perplexity.

    Masked PLL needs one forward pass per residue. Those passes are run in chunks of
    `max_masked_batch` rows rather than one `len(seq)`-row batch, which would allocate
    `len(seq) x (len(seq) + len(context_prefix) + 2)` tokens at once and exhaust GPU memory on
    longer sequences.
    """
    if not sequences:
        return []

    prefix = context_prefix.strip().upper()
    prefix_allowed = set(STANDARD_AA) | {"X", "U", "O", "B", "Z"}
    bad_prefix = sorted(set(prefix) - prefix_allowed)
    if bad_prefix:
        raise ValueError(
            f"context_prefix contains invalid characters {bad_prefix!r}; "
            "expected uppercase 1-letter amino acid codes."
        )

    std_aa_set = set(STANDARD_AA)
    cleaned_seqs: list[str] = []
    for raw_seq in sequences:
        seq = raw_seq.strip().upper()
        if not seq:
            raise ValueError(f"Sequences for ESM-2 PLL scoring must be non-empty; got {raw_seq!r}.")
        bad_chars = sorted(set(seq) - std_aa_set)
        if bad_chars:
            raise ValueError(
                f"Sequence {raw_seq!r} contains non-standard characters {bad_chars!r}; "
                f"expected uppercase 1-letter amino acids from {STANDARD_AA}."
            )
        cleaned_seqs.append(seq)

    if scorer_fn is not None:
        results: list[dict[str, float]] = []
        for seq in cleaned_seqs:
            pll = float(scorer_fn(seq))
            results.append({"esm2_pll_mean": round(pll, 4), "esm2_perplexity": round(math.exp(-pll), 4)})
        return results

    import torch

    if tokenizer is None or model is None:
        from transformers import AutoTokenizer, EsmForMaskedLM

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
        if model is None:
            model = EsmForMaskedLM.from_pretrained(model_name).to(dev)
    else:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(dev)
    model.eval()
    mask_id = tokenizer.mask_token_id
    unk_id = getattr(tokenizer, "unk_token_id", None)

    prefix_offset = len(prefix)

    out: list[dict[str, float]] = []
    with torch.no_grad():
        for seq in cleaned_seqs:
            full = f"{prefix}{seq}" if prefix else seq
            toks = tokenizer(full, return_tensors="pt", add_special_tokens=True)
            input_ids = toks["input_ids"][0]
            l_seq = len(seq)
            # ESM-2 emits exactly <cls> + one token per residue + <eos>, so residue `pos` of the
            # binder sits at 1 + prefix_offset + pos. Verify it rather than trust it: a stray
            # lowercase or non-standard character collapses to a single <unk>, which would shift
            # every index and silently score the wrong residues.
            if len(input_ids) != 1 + prefix_offset + l_seq + 1:
                raise ValueError(
                    f"ESM-2 tokenization of {seq!r} produced {len(input_ids)} tokens; expected "
                    f"{1 + prefix_offset + l_seq + 1} (<cls> + prefix + sequence + <eos>). "
                    "Sequences and context_prefix must be plain uppercase 1-letter residues."
                )
            positions = [1 + prefix_offset + pos for pos in range(l_seq)]
            targets = [int(input_ids[i].item()) for i in positions]
            if unk_id is not None and unk_id in targets:
                raise ValueError(
                    f"ESM-2 tokenization of {seq!r} produced an <unk> token (id={unk_id}) "
                    "inside the target sequence span."
                )

            total = 0.0
            step = max(1, int(max_masked_batch))
            for lo in range(0, l_seq, step):
                hi = min(lo + step, l_seq)
                batch = input_ids.unsqueeze(0).repeat(hi - lo, 1).to(dev)
                for row, pos in enumerate(range(lo, hi)):
                    batch[row, positions[pos]] = mask_id
                logits = model(input_ids=batch).logits
                log_probs = torch.log_softmax(logits, dim=-1)
                row_idx = torch.arange(hi - lo, device=dev)
                pos_idx = torch.tensor(positions[lo:hi], device=dev)
                tgt_idx = torch.tensor(targets[lo:hi], device=dev)
                total += float(log_probs[row_idx, pos_idx, tgt_idx].sum().item())
            pll_mean = total / max(l_seq, 1)
            out.append({"esm2_pll_mean": round(pll_mean, 4), "esm2_perplexity": round(math.exp(-pll_mean), 4)})
    return out


@lru_cache(maxsize=32768)
def _biophysical_objective(
    seq: str,
    secondary_mode: str,
    disallow_cysteine: bool,
    ph: float = 7.4,
    min_gravy: float = -2.5,
    max_gravy: float = 0.8,
    max_liabilities: int = 1,
) -> float:
    """Compute mode-specific biophysical fitness used by MCMC sequence optimization.

    Pure in all seven arguments, so it is memoized with a bounded cache: annealing revisits the
    same sequence many times. `include_pi=False` skips the bisection isoelectric point, which no
    branch below reads.
    """
    p = profile_peptide_sequence(
        seq,
        ph=ph,
        secondary_mode=secondary_mode,
        disallow_cysteine=disallow_cysteine,
        max_liabilities=max_liabilities,
        min_gravy=min_gravy,
        max_gravy=max_gravy,
        include_pi=False,
    )
    score = 0.0
    if secondary_mode == "disordered_lea":
        score += 3.2 * float(p["mu_h_win11"])
        score += 2.2 * float(p["aekq_fraction"])
        score += 1.4 * float(np.clip(float(p["uversky_gap"]), -0.25, 0.35))
        score += 0.32 * float(p["n_helical_salt_bridges"])
        score -= 0.25 * float(p["n_charge_repulsions"])
        score += 0.8 * float(p["helicity_score"])
        if not (-2.0 <= float(p["net_charge"]) <= 5.0):
            score -= 0.6 * min(abs(float(p["net_charge"]) - 1.5), 4.0)
    elif secondary_mode == "alpha_helix":
        score += 3.0 * float(p["mu_h"])
        score += 1.8 * float(p["helicity_score"])
        score += 0.30 * float(p["n_helical_salt_bridges"])
        score -= 0.22 * float(p["n_charge_repulsions"])
        if float(p["gravy"]) > 0.6:
            score -= 1.2 * (float(p["gravy"]) - 0.6)
    elif secondary_mode == "beta_strand":
        mu_weight = 1.3 if len(seq) >= 8 else 0.75
        score += mu_weight * float(p["mu_h"])
        score += 1.8 * float(p["beta_propensity_score"])
        score += 0.25 * int(p["n_strand_ion_pairs"])
        score -= 0.45 * int(p["n_strand_charge_repulsions"])
        score -= 0.5 * abs(float(p["gravy"]) + 0.2)
        score -= 2.2 * max(0.0, float(p["mean_abs_charge"]) - 0.36)
    else:
        score += 1.4 * float(p["mu_h"])
        score -= 0.4 * abs(float(p["gravy"]) + 0.6)

    score -= 0.65 * int(p["n_liabilities"])
    if disallow_cysteine and "C" in seq:
        score -= 5.0
    return float(score)


def run_biophysical_motif_mcmc(
    length: int | None = None,
    seed_sequence: str | None = None,
    fixed_positions_1based: list[int] | None = None,
    motif_pattern: str | None = None,
    secondary_mode: str = "disordered_lea",
    num_candidates: int = 48,
    mcmc_steps: int = 250,
    disallow_cysteine: bool = True,
    seed: int = 202701,
    engine_label: str = "motif_mcmc",
    ph: float = 7.4,
    min_gravy: float = -2.5,
    max_gravy: float = 0.8,
    max_liabilities: int = 1,
) -> list[dict[str, Any]]:
    """Fast pure-NumPy simulated-annealing designer for amphipathic, helical, and LEA motifs."""
    rng = np.random.default_rng(seed)
    ph_key = round(float(ph), 4)
    min_g_key = round(float(min_gravy), 4)
    max_g_key = round(float(max_gravy), 4)
    max_l_key = int(max_liabilities)
    alphabet = [aa for aa in STANDARD_AA if not (disallow_cysteine and aa == "C")]
    if secondary_mode == "disordered_lea":
        # Mildly enrich helix-forming / hydrophilic / LEA-characteristic alphabet during proposals
        proposal_pool = list("AEKQLVRIWYFSTDGHN") if disallow_cysteine else list("AEKQLVRIWYFSTDGHNC")
    elif secondary_mode == "alpha_helix":
        proposal_pool = list("AEKLQRIWFYVHSTND") if disallow_cysteine else list("AEKLQRIWFYVHSTNDC")
    else:
        proposal_pool = alphabet

    fixed_map: dict[int, str] = {}
    if motif_pattern:
        pat = motif_pattern.strip().upper()
        for idx, ch in enumerate(pat):
            if ch != "X":
                fixed_map[idx] = ch
        eff_len = len(pat)
    elif seed_sequence:
        eff_len = len(seed_sequence.strip())
    else:
        eff_len = int(length or 14)

    seed_clean = seed_sequence.strip().upper() if seed_sequence else None
    if seed_clean and len(seed_clean) == eff_len:
        for pos1 in (fixed_positions_1based or []):
            idx0 = int(pos1) - 1
            if 0 <= idx0 < eff_len:
                fixed_map[idx0] = seed_clean[idx0]

    mutable_idx = [i for i in range(eff_len) if i not in fixed_map]
    if not mutable_idx:
        seq0 = "".join(fixed_map.get(i, "A") for i in range(eff_len))
        return [{"candidate_id": f"{engine_label}_001", "sequence": seq0, "engine": engine_label}]

    n_restarts = max(8, min(num_candidates * 2, 96))
    seen: dict[str, float] = {}

    for r_idx in range(n_restarts):
        if seed_clean and len(seed_clean) == eff_len and r_idx % 2 == 0:
            cur = list(seed_clean)
            # Apply 2-3 initial mutations for exploration diversity
            for _ in range(min(3, len(mutable_idx))):
                pos = int(rng.choice(mutable_idx))
                cur[pos] = str(rng.choice(proposal_pool))
        else:
            cur = [str(rng.choice(proposal_pool)) for _ in range(eff_len)]
        for idx_f, ch_f in fixed_map.items():
            cur[idx_f] = ch_f

        cur_seq = "".join(cur)
        cur_score = _biophysical_objective(
            cur_seq, secondary_mode, disallow_cysteine, ph_key, min_g_key, max_g_key, max_l_key
        )
        best_seq, best_score = cur_seq, cur_score

        t_start, t_end = 0.65, 0.06
        for step in range(max(1, mcmc_steps)):
            frac = step / max(mcmc_steps - 1, 1)
            temp = t_start * ((t_end / t_start) ** frac)
            cand = list(cur)
            n_mut = 2 if (rng.random() < 0.20 and len(mutable_idx) >= 2) else 1
            for pos in rng.choice(mutable_idx, size=n_mut, replace=False):
                cand[int(pos)] = str(rng.choice(proposal_pool))
            cand_seq = "".join(cand)
            cand_score = _biophysical_objective(
                cand_seq, secondary_mode, disallow_cysteine, ph_key, min_g_key, max_g_key, max_l_key
            )
            delta = cand_score - cur_score
            if delta >= 0.0 or rng.random() < math.exp(max(-30.0, delta / temp)):
                cur, cur_seq, cur_score = cand, cand_seq, cand_score
                if cur_score > best_score:
                    best_seq, best_score = cur_seq, cur_score

        if best_seq not in seen or best_score > seen[best_seq]:
            seen[best_seq] = best_score
        if cur_seq not in seen:
            seen[cur_seq] = cur_score

    ranked = sorted(seen.items(), key=lambda kv: kv[1], reverse=True)[: max(num_candidates, 1)]
    return [
        {
            "candidate_id": f"{engine_label}_{idx:03d}",
            "sequence": seq,
            "engine": engine_label,
            "mcmc_objective": round(float(sc), 4),
        }
        for idx, (seq, sc) in enumerate(ranked, start=1)
    ]


def run_esm2_mcmc_design(
    seed_sequence: str,
    fixed_positions_1based: list[int] | None = None,
    num_candidates: int = 32,
    mcmc_steps: int = 160,
    secondary_mode: str = "alpha_helix",
    disallow_cysteine: bool = True,
    model_name: str = "facebook/esm2_t12_35M_UR50D",
    seed: int = 202701,
    scorer_fn: Any | None = None,
    ph: float = 7.4,
    min_gravy: float = -2.5,
    max_gravy: float = 0.8,
    max_liabilities: int = 1,
) -> list[dict[str, Any]]:
    """Generate diverse motif-constrained peptides scored by ESM-2 masked PLL + biophysics."""
    raw = run_biophysical_motif_mcmc(
        seed_sequence=seed_sequence,
        fixed_positions_1based=fixed_positions_1based,
        secondary_mode=secondary_mode,
        num_candidates=num_candidates,
        mcmc_steps=mcmc_steps,
        disallow_cysteine=disallow_cysteine,
        seed=seed,
        engine_label="esm2_mcmc",
        ph=ph,
        min_gravy=min_gravy,
        max_gravy=max_gravy,
        max_liabilities=max_liabilities,
    )
    seqs = [c["sequence"] for c in raw]
    pll_rows = score_sequences_esm2_pll(seqs, model_name=model_name, scorer_fn=scorer_fn)
    for cand, pll in zip(raw, pll_rows):
        cand.update(pll)
    return raw


# ---------------------------------------------------------------------------
# Engine 4: Optional RFdiffusion De Novo Backbone Generator Wrapper
# ---------------------------------------------------------------------------

def build_rfdiffusion_command(
    receptor_pdb: str | Path,
    out_prefix: str | Path,
    contig_str: str,
    hotspot_res: list[str] | None = None,
    num_designs: int = 10,
    rfdiffusion_script: str | Path = "run_inference.py",
    python_bin: str = "python",
) -> list[str]:
    """Construct a reproducible RFdiffusion CLI command for binder backbone generation."""
    cmd = [
        python_bin,
        str(Path(rfdiffusion_script).resolve()),
        f"inference.input_pdb={Path(receptor_pdb).resolve().as_posix()}",
        f"inference.output_prefix={Path(out_prefix).resolve().as_posix()}",
        f"inference.num_designs={int(num_designs)}",
        f"contigmap.contigs=[{contig_str}]",
    ]
    if hotspot_res:
        formatted = ",".join(h.replace(":", "") for h in hotspot_res)
        cmd.append(f"ppi.hotspot_res=[{formatted}]")
    return cmd


def collect_rfdiffusion_backbones(out_dir: str | Path) -> list[Path]:
    """Collect diffused complex backbone PDBs sorted deterministically for ProteinMPNN."""
    odir = Path(out_dir)
    if not odir.is_dir():
        return []
    return sorted(p for p in odir.glob("*.pdb") if p.is_file() and p.stat().st_size > 200)
