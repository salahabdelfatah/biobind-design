"""PDB fetching, cleaning, chain extraction, and interface anchor/hotspot detection."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# Modified / protonation-state polymeric residues mapped strictly onto the 20 standard AA letters
# accepted by ProteinMPNN's StructureDataset (never 'U' or 'O').
MODIFIED_POLYMER_AA3: dict[str, str] = {
    "MSE": "M", "CSO": "C", "SEP": "S", "TPO": "T", "PTR": "Y",
    "HYP": "P", "MLY": "K", "PCA": "E",
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "CYX": "C", "CYM": "C",
    "ASH": "D", "GLH": "E", "LYN": "K",
}

AA3_TO_AA1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    **MODIFIED_POLYMER_AA3,
}

WATER_RESNAMES = {"HOH", "WAT", "TIP", "TIP3", "SOL", "DOD"}


def _is_hydrogen(atom_name: str, elem: str) -> bool:
    el = elem.strip().upper()
    if el in {"H", "D"}:
        return True
    an = atom_name.strip().upper()
    return bool(an) and (an.startswith("H") or (len(an) >= 2 and an[0].isdigit() and an[1] == "H"))


def _format_pdb_atom_line(
    rec_type: str,
    serial: int,
    atom_name: str,
    resname: str,
    chain: str,
    resnum: int,
    icode: str,
    x: float,
    y: float,
    z: float,
    occ: float = 1.0,
    bfac: float = 0.0,
    elem: str = "",
) -> str:
    an = f" {atom_name:<3s}" if len(atom_name.strip()) < 4 else f"{atom_name.strip():4s}"
    el = elem.strip().upper()[:2] or "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
    ic = (icode or " ")[0]
    ch = (chain or "A")[0]
    return (
        f"{rec_type:<6s}{serial % 100000:5d} {an:4s} {resname.strip().upper():>3s} "
        f"{ch:1s}{resnum:4d}{ic:1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
        f"{occ:6.2f}{bfac:6.2f}          {el:>2s}"
    )


def fetch_rcsb_structure(pdb_id: str, out_dir: str | Path, timeout_s: float = 30.0) -> Path:
    """Download an experimental PDB file from RCSB (reusing cached copy if present)."""
    code = pdb_id.strip().upper()
    if len(code) != 4 or not code.isalnum():
        raise ValueError(f"Expected 4-character alphanumeric PDB ID, got {pdb_id!r}.")
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    target = odir / f"{code}.pdb"
    if target.is_file() and target.stat().st_size > 200:
        return target
    url = f"https://files.rcsb.org/download/{code}.pdb"
    req = urllib.request.Request(url, headers={"User-Agent": "biobind-design/0.1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read()
    target.write_bytes(data)
    return target


def extract_chain_residues(pdb_path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse protein chains returning sequences, Cα positions, backbone atoms, and heavy coords."""
    src = Path(pdb_path)
    chain_order: dict[str, list[tuple[int, str]]] = {}
    res_map: dict[tuple[str, int, str], dict[str, Any]] = {}

    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if len(raw) < 54:
            continue
        alt = raw[16]
        if alt not in {" ", "A"}:
            continue
        atom_name = raw[12:16].strip()
        resname = raw[17:20].strip().upper()
        if rec != "ATOM" and not (rec == "HETATM" and resname in MODIFIED_POLYMER_AA3):
            continue
        if resname in WATER_RESNAMES:
            continue
        chain = raw[21].strip() or "A"
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue
        icode = raw[26].strip() if len(raw) > 26 else ""
        elem = raw[76:78] if len(raw) >= 78 else ""
        if _is_hydrogen(atom_name, elem):
            continue
        xyz = np.array([float(raw[30:38]), float(raw[38:46]), float(raw[46:54])], dtype=np.float64)

        key = (chain, resnum, icode)
        if key not in res_map:
            chain_order.setdefault(chain, []).append((resnum, icode))
            res_map[key] = {
                "chain": chain,
                "resname": resname,
                "aa": AA3_TO_AA1.get(resname, "X"),
                "resnum": resnum,
                "icode": icode,
                "canonical_id": f"{chain}:{resname}:{resnum}{icode}",
                "coords_list": [],
                "backbone": {},
                "ca_xyz": None,
            }
        entry = res_map[key]
        entry["coords_list"].append(xyz)
        if atom_name in {"N", "CA", "C", "O"} and atom_name not in entry["backbone"]:
            entry["backbone"][atom_name] = xyz
        if atom_name == "CA" and entry["ca_xyz"] is None:
            entry["ca_xyz"] = xyz

    out: dict[str, dict[str, Any]] = {}
    for ch, rkeys in chain_order.items():
        residues: list[dict[str, Any]] = []
        seq_chars: list[str] = []
        for seq_idx_1, (rnum, ic) in enumerate(rkeys, start=1):
            entry = res_map[(ch, rnum, ic)]
            coords = np.asarray(entry.pop("coords_list"), dtype=np.float64)
            entry["heavy_coords"] = coords
            entry["ca_xyz"] = entry["ca_xyz"] if entry["ca_xyz"] is not None else coords.mean(axis=0)
            entry["seq_idx_1"] = seq_idx_1
            residues.append(entry)
            seq_chars.append(entry["aa"])
        out[ch] = {"sequence": "".join(seq_chars), "residues": residues}
    return out


def split_receptor_and_binder(
    pdb_path: str | Path,
    out_dir: str | Path,
    job_name: str,
    receptor_chains: list[str],
    binder_chain: str | None = None,
) -> dict[str, Path | None]:
    """Write clean protein-only complex, receptor, and binder PDB files.

    Retains polymeric modified amino acids listed in `MODIFIED_POLYMER_AA3` (e.g. `MSE`),
    normalizing their record prefix to `ATOM  `, while stripping waters, ions, and non-polymer
    `HETATM` ligands.
    """
    src = Path(pdb_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    rec_set = {c.strip() for c in receptor_chains if c.strip()}
    if not rec_set:
        raise ValueError("receptor_chains must contain at least one chain identifier.")
    bind_ch = binder_chain.strip() if binder_chain else None
    if bind_ch and bind_ch in rec_set:
        raise ValueError(
            f"binder_chain={bind_ch!r} must not overlap receptor_chains={sorted(rec_set)!r}."
        )

    rec_lines: list[str] = []
    bind_lines: list[str] = []
    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if len(raw) < 54:
            continue
        if raw[16] not in {" ", "A"}:
            continue
        resname = raw[17:20].strip().upper()
        is_mod_het = rec == "HETATM" and resname in MODIFIED_POLYMER_AA3
        if rec != "ATOM" and not is_mod_het:
            continue
        if resname in WATER_RESNAMES:
            continue
        atom_name = raw[12:16].strip()
        elem = raw[76:78] if len(raw) >= 78 else ""
        if _is_hydrogen(atom_name, elem):
            continue
        chain = raw[21].strip() or "A"
        clean_line = ("ATOM  " + raw[6:16] if is_mod_het else raw[:16]) + " " + raw[17:]
        if chain in rec_set:
            rec_lines.append(clean_line)
        elif bind_ch and chain == bind_ch:
            bind_lines.append(clean_line)

    if not rec_lines:
        raise ValueError(f"No receptor ATOM records found for chains {sorted(rec_set)} in {src}.")

    rec_pdb = odir / f"{job_name}_receptor.pdb"
    rec_pdb.write_text("\n".join(rec_lines + ["TER", "END"]) + "\n", encoding="utf-8")

    bind_pdb: Path | None = None
    cplx_pdb = odir / f"{job_name}_complex_clean.pdb"
    if bind_lines:
        bind_pdb = odir / f"{job_name}_binder.pdb"
        bind_pdb.write_text("\n".join(bind_lines + ["TER", "END"]) + "\n", encoding="utf-8")
        cplx_pdb.write_text("\n".join(rec_lines + ["TER"] + bind_lines + ["TER", "END"]) + "\n", encoding="utf-8")
    else:
        cplx_pdb.write_text("\n".join(rec_lines + ["TER", "END"]) + "\n", encoding="utf-8")

    return {
        "complex_clean_pdb": cplx_pdb,
        "receptor_pdb": rec_pdb,
        "binder_pdb": bind_pdb,
    }


def detect_interface_contacts(
    pdb_path: str | Path,
    receptor_chains: list[str],
    binder_chain: str,
    cutoff_a: float = 4.5,
    anchor_cutoff_a: float = 3.6,
) -> dict[str, Any]:
    """Identify binder anchor residues, interface rim, and receptor hotspot residues from 3D coords."""
    if binder_chain in set(receptor_chains):
        raise ValueError(
            f"binder_chain={binder_chain!r} must not overlap receptor_chains={receptor_chains!r}."
        )
    chains = extract_chain_residues(pdb_path)
    if binder_chain not in chains:
        raise ValueError(
            f"binder_chain={binder_chain!r} not found in {pdb_path}; available: {sorted(chains.keys())}"
        )
    rec_residues: list[dict[str, Any]] = []
    for ch in receptor_chains:
        if ch in chains:
            rec_residues.extend(chains[ch]["residues"])
    if not rec_residues:
        raise ValueError(
            f"None of receptor_chains={receptor_chains!r} found in {pdb_path}; available: {sorted(chains.keys())}"
        )

    bind_info = chains[binder_chain]
    bind_res = bind_info["residues"]

    rec_min_d = [float("inf")] * len(rec_residues)
    binder_profile: list[dict[str, Any]] = []
    suggested_fixed: list[int] = []
    ca_skip_cutoff = max(cutoff_a, anchor_cutoff_a) + 20.0

    for br in bind_res:
        bc = br["heavy_coords"]
        br_has_ca = "CA" in br["backbone"]
        min_d = float("inf")
        n_contacts = 0
        for idx_r, rr in enumerate(rec_residues):
            if br_has_ca and "CA" in rr["backbone"]:
                if float(np.linalg.norm(br["ca_xyz"] - rr["ca_xyz"])) > ca_skip_cutoff:
                    continue
            rc = rr["heavy_coords"]
            diff = bc[:, None, :] - rc[None, :, :]
            d = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
            rec_min_d[idx_r] = min(rec_min_d[idx_r], d)
            min_d = min(min_d, d)
            if d <= cutoff_a:
                n_contacts += 1

        if min_d <= anchor_cutoff_a:
            role = "pocket_anchor"
            suggested_fixed.append(int(br["seq_idx_1"]))
        elif min_d <= cutoff_a:
            role = "interface_rim"
        else:
            role = "solvent_exposed"

        binder_profile.append(
            {
                "pos_1based": int(br["seq_idx_1"]),
                "aa": br["aa"],
                "resnum": int(br["resnum"]),
                "icode": br["icode"],
                "min_dist_to_receptor_a": round(min_d, 3) if np.isfinite(min_d) else None,
                "n_receptor_contacts": n_contacts,
                "role": role,
            }
        )

    receptor_hotspots = [
        f"{rr['chain']}:{rr['resnum']}{rr['icode']}"
        for rr, md in zip(rec_residues, rec_min_d)
        if md <= cutoff_a
    ]

    return {
        "binder_sequence": bind_info["sequence"],
        "binder_profile": binder_profile,
        "suggested_fixed_positions_1based": suggested_fixed,
        "receptor_hotspots": receptor_hotspots,
    }
