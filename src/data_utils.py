"""Data ingestion, PDB 3D shell annotation, epistasis, and rescue labeling.

Standardizes all four benchmark datasets into a unified schema on a common
log10 relative-fitness scale (y_wt = 0.0):
  - ctxm14_amp : CTX-M-14 beta-lactamase on ampicillin (Palzkill Lab)
  - ctxm14_ctx : CTX-M-14 beta-lactamase on cefotaxime (Palzkill Lab)
  - trpb       : Tm9D8* TrpB 4-site active-site landscape (Johnston et al. 2024)
  - gb1        : Protein G B1 domain binding IgG-Fc (Olson et al. 2014)
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

logger = logging.getLogger(__name__)

RANDOM_SEED: int = 42

# Standardized schema columns required by AGENTS.md
PROCESSED_COLUMNS: List[str] = [
    "dataset",
    "pos_a",
    "pos_b",
    "wt_a",
    "wt_b",
    "mut_a",
    "mut_b",
    "shell_a",
    "shell_b",
    "shell_pair",
    "y_wt",
    "y_a",
    "y_b",
    "y_ab",
    "delta_epi",
    "is_rescue",
]

# Shell distance cutoffs (Angstroms, minimum heavy-atom distance)
SHELL_FIRST_CUTOFF: float = 5.0
SHELL_SECOND_CUTOFF: float = 9.0
SHELL_ORDER: Dict[str, int] = {"1st": 0, "2nd": 1, "distal": 2}

# Quantitative fitness & rescue definitions on log10 relative-to-WT scale (y_wt = 0.0):
#   tau_del    = -0.30 (~50% loss of wild-type function: 10^-0.30 = 0.501)
#   tau_rescue = -0.15 (>70.8% of wild-type function restored: 10^-0.15 = 0.708)
LOG_PSEUDOCOUNT: float = 1e-3
TAU_DEL: float = -0.30
TAU_RESCUE: float = -0.15
# Scale-aware partial rescue cutoff for KRAS-RAF1 DiMSum bindingPCA (WT=0.0, stop codons=-1.0):
# requires recovery into the functional upper half (y_ab > -0.50) with >= +0.10 gain over y_a & delta_epi > 0.
KRAS_TAU_RESCUE: float = -0.50
KRAS_MIN_GAIN: float = 0.10
GB1_MAX_ROWS: int = 50_000

# Canonical catalytic / active-site metadata
CTXM14_CATALYTIC_POSITIONS: Tuple[int, ...] = (70, 73, 130, 166)
TRPB_POSITIONS: Tuple[int, ...] = (183, 184, 227, 228)
TRPB_WT_MOTIF: str = "VFVS"
GB1_WT_SEQ: str = "QYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
# Known 3 construct substitutions between Olson et al. GB1 (pos 1..55) and 1FCC Chain C (pos 2..56)
GB1_KNOWN_CONSTRUCT_DIFFS: Dict[int, Tuple[str, str]] = {
    1: ("Q", "T"),  # Documented T228Q template substitution in Olson et al.
    5: ("I", "V"),
    6: ("L", "I"),
}
# Human KRAS (residues 1..167 resolved in 6VJJ Chain A; 100% exact match to MaveDB urn:mavedb:00000115-a)
KRAS_WT_SEQ_167: str = (
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG"
    "QEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDL"
    "PSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHK"
)

# Reproducible raw data & RCSB PDB download URLs
RAW_DATA_URLS: Dict[str, str] = {
    "DMS_doubles_amp.txt": (
        "https://raw.githubusercontent.com/Palzkill-Lab/CTXM_epistasis/main/"
        "DMS2_processed_data/DMS_doubles_amp.txt"
    ),
    "DMS_doubles_ctx.txt": (
        "https://raw.githubusercontent.com/Palzkill-Lab/CTXM_epistasis/main/"
        "DMS2_processed_data/DMS_doubles_ctx.txt"
    ),
    "trpb_fitness.csv": (
        "https://raw.githubusercontent.com/soldatmat/PELLM/master/"
        "data/TrpB/fitness.csv"
    ),
    "gb1_mavedb_scores.csv": (
        "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000105-a-1/scores"
    ),
    "kras_raf1_block1.csv": (
        "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000115-a-22/scores"
    ),
    "kras_raf1_block2.csv": (
        "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000115-a-25/scores"
    ),
    "kras_raf1_block3.csv": (
        "https://api.mavedb.org/api/v1/score-sets/urn:mavedb:00000115-a-24/scores"
    ),
    "1YLT.pdb": "https://files.rcsb.org/download/1YLT.pdb",
    "4PM5.pdb": "https://files.rcsb.org/download/4PM5.pdb",
    "7K2Y.pdb": "https://files.rcsb.org/download/7K2Y.pdb",
    "8VHH.pdb": "https://files.rcsb.org/download/8VHH.pdb",
    "1FCC.pdb": "https://files.rcsb.org/download/1FCC.pdb",
    "6VJJ.pdb": "https://files.rcsb.org/download/6VJJ.pdb",
}


def download_file(url: str, dest: Path, force: bool = False, timeout: int = 120) -> Path:
    """Stream-download a file to ``dest`` unless it already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.info("Using cached raw file: %s", dest)
        return dest
    logger.info("Downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        tmp_path.replace(dest)
    return dest


def download_raw_data(raw_dir: Path, force: bool = False) -> Dict[str, Path]:
    """Ensure all raw DMS datasets and wild-type PDB structures are downloaded."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for filename, url in RAW_DATA_URLS.items():
        paths[filename] = download_file(url, raw_dir / filename, force=force)
    return paths


def assign_shell(
    distance_angstrom: float,
    first_cutoff: float = SHELL_FIRST_CUTOFF,
    second_cutoff: float = SHELL_SECOND_CUTOFF,
) -> str:
    """Assign 1st (<5.0 A), 2nd (5.0-9.0 A), or distal (>9.0 A) shell."""
    if distance_angstrom < first_cutoff:
        return "1st"
    if distance_angstrom <= second_cutoff:
        return "2nd"
    return "distal"


def _heavy_atom_coords(atoms: Iterable) -> np.ndarray:
    coords = [a.get_coord() for a in atoms if getattr(a, "element", "").strip().upper() != "H"]
    if not coords:
        raise ValueError("No heavy atoms found for distance calculation.")
    return np.asarray(coords, dtype=np.float64)


def min_heavy_atom_distance(residue, target_coords: np.ndarray) -> float:
    """Minimum Euclidean distance (Angstroms) between heavy atoms of a residue and target."""
    res_coords = _heavy_atom_coords(residue.get_atoms())
    diff = res_coords[:, None, :] - target_coords[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(dists.min())


def compute_epistasis(
    y_ab: np.ndarray | pd.Series | float,
    y_a: np.ndarray | pd.Series | float,
    y_b: np.ndarray | pd.Series | float,
    y_wt: np.ndarray | pd.Series | float,
) -> np.ndarray | pd.Series | float:
    """Pairwise epistasis: delta_epi = y_AB - (y_A + y_B - y_WT)."""
    return y_ab - (y_a + y_b - y_wt)


def compute_rescue_label(
    shell_a: pd.Series,
    y_a: pd.Series,
    y_ab: pd.Series,
    delta_epi: pd.Series,
    tau_del: float = TAU_DEL,
    tau_rescue: float = TAU_RESCUE,
    min_gain: float = 0.0,
) -> pd.Series:
    """Label compensatory rescues of deleterious 1st-shell mutations."""
    mask = (shell_a == "1st") & (y_a < tau_del) & (y_ab > tau_rescue) & (delta_epi > 0.0)
    if min_gain > 0.0:
        mask = mask & (y_ab > (y_a + min_gain))
    return mask.astype(int)


def orient_and_standardize(
    df: pd.DataFrame,
    dataset_name: str,
    tau_del: float = TAU_DEL,
    tau_rescue: float = TAU_RESCUE,
    min_gain: float = 0.0,
) -> pd.DataFrame:
    """Orient (a, b) pairs so 1st-shell is always pos_a (else pos_a < pos_b) and compute labels."""
    out = df.copy()
    rank_a = out["shell_a"].map(SHELL_ORDER)
    rank_b = out["shell_b"].map(SHELL_ORDER)
    if rank_a.isna().any() or rank_b.isna().any():
        raise ValueError("Invalid shell label found during standardization.")

    swap = (rank_a > rank_b) | ((rank_a == rank_b) & (out["pos_a"] > out["pos_b"]))
    if swap.any():
        for col_a, col_b in [
            ("pos_a", "pos_b"),
            ("wt_a", "wt_b"),
            ("mut_a", "mut_b"),
            ("shell_a", "shell_b"),
            ("y_a", "y_b"),
        ]:
            tmp = out.loc[swap, col_a].copy()
            out.loc[swap, col_a] = out.loc[swap, col_b]
            out.loc[swap, col_b] = tmp

    out["dataset"] = dataset_name
    out["pos_a"] = out["pos_a"].astype(int)
    out["pos_b"] = out["pos_b"].astype(int)
    out["shell_pair"] = out["shell_a"] + "-" + out["shell_b"]
    out["y_wt"] = out["y_wt"].astype(float)
    out["y_a"] = out["y_a"].astype(float)
    out["y_b"] = out["y_b"].astype(float)
    out["y_ab"] = out["y_ab"].astype(float)
    out["delta_epi"] = compute_epistasis(out["y_ab"], out["y_a"], out["y_b"], out["y_wt"])
    out["is_rescue"] = compute_rescue_label(
        out["shell_a"],
        out["y_a"],
        out["y_ab"],
        out["delta_epi"],
        tau_del=tau_del,
        tau_rescue=tau_rescue,
        min_gain=min_gain,
    )
    return (
        out[PROCESSED_COLUMNS]
        .sort_values(["pos_a", "pos_b", "mut_a", "mut_b"])
        .reset_index(drop=True)
    )


def annotate_ctxm14_shells(
    pdb_path: Path,
    positions_to_wt: Optional[Mapping[int, str]] = None,
) -> Tuple[Dict[int, str], Dict[int, float]]:
    """Compute CTX-M-14 residue distances to catalytic quartet (Ser70, Lys73, Ser130, Glu166).

    Uses wild-type crystal structure 1YLT (Chain A, Ambler numbering).
    """
    parser = PDBParser(QUIET=True)
    chain = parser.get_structure("1YLT", str(pdb_path))[0]["A"]
    res_map = {r.id[1]: r for r in chain if r.id[0] == " "}

    cat_atoms = []
    for cat_pos in CTXM14_CATALYTIC_POSITIONS:
        if cat_pos not in res_map:
            raise KeyError(f"Catalytic residue {cat_pos} missing in {pdb_path}")
        cat_atoms.extend(res_map[cat_pos].get_atoms())
    target_coords = _heavy_atom_coords(cat_atoms)

    if positions_to_wt is not None:
        for pos, expected_aa in positions_to_wt.items():
            if pos not in res_map:
                raise KeyError(f"CTX-M-14 DMS position {pos} missing from PDB {pdb_path}")
            pdb_aa = seq1(res_map[pos].resname)
            if pdb_aa != expected_aa:
                raise ValueError(
                    f"CTX-M-14 sequence mismatch at pos {pos}: DMS={expected_aa}, PDB={pdb_aa}"
                )

    distances: Dict[int, float] = {}
    shells: Dict[int, str] = {}
    for pos, res in res_map.items():
        d = min_heavy_atom_distance(res, target_coords)
        distances[pos] = d
        shells[pos] = assign_shell(d)
    return shells, distances


def annotate_trpb_shells(pdb_path: Path) -> Tuple[Dict[int, str], Dict[int, float]]:
    """Compute Tm9D8* TrpB residue distances to the bound PLP cofactor in 8VHH (Chain A)."""
    parser = PDBParser(QUIET=True)
    chain = parser.get_structure("8VHH", str(pdb_path))[0]["A"]
    res_map = {r.id[1]: r for r in chain if r.id[0] == " "}

    plp_residues = [r for r in chain if r.resname == "PLP"]
    if not plp_residues:
        raise ValueError(f"PLP cofactor not found in Chain A of {pdb_path}")
    target_coords = _heavy_atom_coords(plp_residues[0].get_atoms())

    for pos, expected_aa in zip(TRPB_POSITIONS, TRPB_WT_MOTIF):
        if pos not in res_map:
            raise KeyError(f"TrpB DMS position {pos} missing in {pdb_path}")
        pdb_aa = seq1(res_map[pos].resname)
        if pdb_aa != expected_aa:
            raise ValueError(
                f"TrpB sequence mismatch at pos {pos}: DMS={expected_aa}, PDB={pdb_aa}"
            )

    distances: Dict[int, float] = {}
    shells: Dict[int, str] = {}
    for pos, res in res_map.items():
        d = min_heavy_atom_distance(res, target_coords)
        distances[pos] = d
        shells[pos] = assign_shell(d)
    return shells, distances


def annotate_gb1_shells(
    pdb_path: Path,
    mave_pos_to_wt: Optional[Mapping[int, str]] = None,
) -> Tuple[Dict[int, str], Dict[int, float]]:
    """Compute GB1 residue distances to the bound IgG-Fc partner chain in 1FCC.

    Maps MaveDB 1-indexed positions (1..55, starting at Q2 of full-length GB1) to
    1FCC Chain C residues (2..56), computing minimum heavy-atom distance to IgG-Fc Chain A.
    """
    parser = PDBParser(QUIET=True)
    model = parser.get_structure("1FCC", str(pdb_path))[0]
    fc_chain = model["A"]
    gb1_chain = model["C"]

    fc_atoms = [a for r in fc_chain if r.id[0] == " " for a in r.get_atoms()]
    target_coords = _heavy_atom_coords(fc_atoms)
    gb1_res_map = {r.id[1]: r for r in gb1_chain if r.id[0] == " "}

    check_map = mave_pos_to_wt if mave_pos_to_wt is not None else {
        i: aa for i, aa in enumerate(GB1_WT_SEQ, start=1)
    }
    for mave_pos, expected_aa in check_map.items():
        pdb_pos = mave_pos + 1
        if pdb_pos not in gb1_res_map:
            raise KeyError(f"GB1 mapped PDB residue {pdb_pos} missing in {pdb_path}")
        pdb_aa = seq1(gb1_res_map[pdb_pos].resname)
        if pdb_aa != expected_aa:
            known = GB1_KNOWN_CONSTRUCT_DIFFS.get(mave_pos)
            if known != (expected_aa, pdb_aa):
                raise ValueError(
                    f"Unexpected GB1 alignment mismatch at MaveDB pos {mave_pos} "
                    f"(1FCC {pdb_pos}): DMS={expected_aa}, PDB={pdb_aa}"
                )

    distances: Dict[int, float] = {}
    shells: Dict[int, str] = {}
    for mave_pos in range(1, len(GB1_WT_SEQ) + 1):
        d = min_heavy_atom_distance(gb1_res_map[mave_pos + 1], target_coords)
        distances[mave_pos] = d
        shells[mave_pos] = assign_shell(d)
    return shells, distances


def annotate_kras_shells(
    pdb_path: Path,
    positions_to_wt: Optional[Mapping[int, str]] = None,
) -> Tuple[Dict[int, str], Dict[int, float]]:
    """Compute KRAS residue distances to the bound RAF1 RBD partner chain in 6VJJ.

    Verifies exact 1-to-1 residue numbering (1..167) between MaveDB KRAS WT sequence
    and 6VJJ Chain A, computing minimum heavy-atom distance to RAF1 RBD Chain B.
    """
    parser = PDBParser(QUIET=True)
    model = parser.get_structure("6VJJ", str(pdb_path))[0]
    kras_chain = model["A"]
    raf1_chain = model["B"]

    raf1_atoms = [a for r in raf1_chain if r.id[0] == " " for a in r.get_atoms()]
    target_coords = _heavy_atom_coords(raf1_atoms)
    kras_res_map = {r.id[1]: r for r in kras_chain if r.id[0] == " " and r.id[1] >= 1}

    check_map = (
        positions_to_wt
        if positions_to_wt is not None
        else {i: aa for i, aa in enumerate(KRAS_WT_SEQ_167, start=1)}
    )
    for pos, expected_aa in check_map.items():
        if pos not in kras_res_map:
            continue
        pdb_aa = seq1(kras_res_map[pos].resname)
        if pdb_aa != expected_aa:
            raise ValueError(
                f"KRAS sequence mismatch at pos {pos}: DMS={expected_aa}, 6VJJ={pdb_aa}"
            )

    distances: Dict[int, float] = {}
    shells: Dict[int, str] = {}
    for pos, res in sorted(kras_res_map.items()):
        d = min_heavy_atom_distance(res, target_coords)
        distances[pos] = d
        shells[pos] = assign_shell(d)
    return shells, distances


def build_ctxm14_dataset(
    raw_path: Path,
    pdb_path: Path,
    dataset_name: str,
    tau_del: float = TAU_DEL,
    tau_rescue: float = TAU_RESCUE,
) -> pd.DataFrame:
    """Parse Palzkill Lab CTX-M-14 DMS2 file (ampicillin or cefotaxime)."""
    raw = pd.read_csv(raw_path, sep=r"\s+")
    raw = raw.dropna(subset=["Pos1", "Pos2", "WT_AA1", "WT_AA2", "Mut1", "Mut2", "fitness1", "fitness2", "fitness"])
    raw = raw[(raw["Mut1"] != "*") & (raw["Mut2"] != "*")]
    raw = raw[(raw["Mut1"] != raw["WT_AA1"]) & (raw["Mut2"] != raw["WT_AA2"])]

    # Deduplicate replicate sub-libraries by keeping the lowest measurement uncertainty (sigma)
    # so (y_a, y_b, y_ab) remain internally consistent within the same library.
    raw = raw.sort_values("sigma", ascending=True).drop_duplicates(
        subset=["Pos1", "Pos2", "Mut1", "Mut2"], keep="first"
    )

    pos_to_wt: Dict[int, str] = {}
    for p, aa in zip(raw["Pos1"].astype(int), raw["WT_AA1"]):
        pos_to_wt[p] = aa
    for p, aa in zip(raw["Pos2"].astype(int), raw["WT_AA2"]):
        pos_to_wt[p] = aa

    shells, _ = annotate_ctxm14_shells(pdb_path, positions_to_wt=pos_to_wt)

    df = pd.DataFrame(
        {
            "pos_a": raw["Pos1"].astype(int),
            "pos_b": raw["Pos2"].astype(int),
            "wt_a": raw["WT_AA1"].astype(str),
            "wt_b": raw["WT_AA2"].astype(str),
            "mut_a": raw["Mut1"].astype(str),
            "mut_b": raw["Mut2"].astype(str),
            "shell_a": raw["Pos1"].astype(int).map(shells),
            "shell_b": raw["Pos2"].astype(int).map(shells),
            "y_wt": 0.0,
            "y_a": raw["fitness1"].astype(float),
            "y_b": raw["fitness2"].astype(float),
            "y_ab": raw["fitness"].astype(float),
        }
    )
    return orient_and_standardize(df, dataset_name=dataset_name, tau_del=tau_del, tau_rescue=tau_rescue)


def build_trpb_dataset(
    raw_path: Path,
    pdb_path: Path,
    pseudocount: float = LOG_PSEUDOCOUNT,
    tau_del: float = TAU_DEL,
    tau_rescue: float = TAU_RESCUE,
) -> pd.DataFrame:
    """Extract WT-referenced (Tm9D8* VFVS) pairwise double mutants from TrpB 20^4 landscape."""
    raw = pd.read_csv(raw_path)
    fit_map: Dict[str, float] = dict(zip(raw["variant"].astype(str), raw["fitness"].astype(float)))
    if TRPB_WT_MOTIF not in fit_map:
        raise KeyError(f"WT motif {TRPB_WT_MOTIF} not found in {raw_path}")

    shells, _ = annotate_trpb_shells(pdb_path)
    wt_fitness = fit_map[TRPB_WT_MOTIF]
    log_wt = float(np.log10(wt_fitness + pseudocount))

    alphabet = sorted({v[0] for v in fit_map.keys()})
    rows = []
    for i in range(len(TRPB_POSITIONS)):
        for j in range(i + 1, len(TRPB_POSITIONS)):
            pos_i, pos_j = TRPB_POSITIONS[i], TRPB_POSITIONS[j]
            wt_i, wt_j = TRPB_WT_MOTIF[i], TRPB_WT_MOTIF[j]
            for mut_i in alphabet:
                if mut_i == wt_i:
                    continue
                s_i = list(TRPB_WT_MOTIF)
                s_i[i] = mut_i
                var_i = "".join(s_i)
                y_i = float(np.log10(fit_map[var_i] + pseudocount) - log_wt)

                for mut_j in alphabet:
                    if mut_j == wt_j:
                        continue
                    s_j = list(TRPB_WT_MOTIF)
                    s_j[j] = mut_j
                    var_j = "".join(s_j)
                    y_j = float(np.log10(fit_map[var_j] + pseudocount) - log_wt)

                    s_ij = list(TRPB_WT_MOTIF)
                    s_ij[i] = mut_i
                    s_ij[j] = mut_j
                    var_ij = "".join(s_ij)
                    y_ij = float(np.log10(fit_map[var_ij] + pseudocount) - log_wt)

                    rows.append(
                        (
                            pos_i,
                            pos_j,
                            wt_i,
                            wt_j,
                            mut_i,
                            mut_j,
                            shells[pos_i],
                            shells[pos_j],
                            0.0,
                            y_i,
                            y_j,
                            y_ij,
                        )
                    )

    df = pd.DataFrame(
        rows,
        columns=[
            "pos_a",
            "pos_b",
            "wt_a",
            "wt_b",
            "mut_a",
            "mut_b",
            "shell_a",
            "shell_b",
            "y_wt",
            "y_a",
            "y_b",
            "y_ab",
        ],
    )
    return orient_and_standardize(df, dataset_name="trpb", tau_del=tau_del, tau_rescue=tau_rescue)


_GB1_SINGLE_RE = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
_GB1_DOUBLE_RE = re.compile(
    r"^p\.\[([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2});([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\]$"
)
_GB1_DELINS_RE = re.compile(
    r"^p\.([A-Z][a-z]{2})(\d+)_([A-Z][a-z]{2})(\d+)delins([A-Z][a-z]{2})([A-Z][a-z]{2})$"
)


def build_gb1_dataset(
    raw_path: Path,
    pdb_path: Path,
    max_rows: Optional[int] = GB1_MAX_ROWS,
    pseudocount: float = LOG_PSEUDOCOUNT,
    tau_del: float = TAU_DEL,
    tau_rescue: float = TAU_RESCUE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Parse Olson et al. GB1 MaveDB CSV, annotate 1FCC shells, and apply compute cap.

    Filters to pairs involving at least one 1st- or 2nd-shell residue, retains 100% of
    compensatory rescues (is_rescue == 1), and deterministically stratifies remaining
    non-rescue pairs by shell_pair to ``max_rows``.
    """
    raw = pd.read_csv(raw_path, usecols=["hgvs_pro", "score"])
    raw = raw.dropna(subset=["hgvs_pro", "score"])

    singles: Dict[Tuple[int, str], float] = {}
    pos_to_wt: Dict[int, str] = {}
    double_records = []

    for hgvs, score in zip(raw["hgvs_pro"].astype(str), raw["score"].astype(float)):
        m = _GB1_SINGLE_RE.match(hgvs)
        if m:
            wt_aa, pos, mut_aa = seq1(m.group(1)), int(m.group(2)), seq1(m.group(3))
            pos_to_wt[pos] = wt_aa
            singles[(pos, mut_aa)] = score
            continue

        m = _GB1_DOUBLE_RE.match(hgvs)
        if m:
            w1, p1, m1 = seq1(m.group(1)), int(m.group(2)), seq1(m.group(3))
            w2, p2, m2 = seq1(m.group(4)), int(m.group(5)), seq1(m.group(6))
            double_records.append((p1, p2, w1, w2, m1, m2, score))
            continue

        m = _GB1_DELINS_RE.match(hgvs)
        if m:
            w1, p1 = seq1(m.group(1)), int(m.group(2))
            w2, p2 = seq1(m.group(3)), int(m.group(4))
            m1, m2 = seq1(m.group(5)), seq1(m.group(6))
            double_records.append((p1, p2, w1, w2, m1, m2, score))
            continue

    shells, _ = annotate_gb1_shells(pdb_path, mave_pos_to_wt=pos_to_wt)
    log_wt = float(np.log10(1.0 + pseudocount))

    rows = []
    for p1, p2, w1, w2, m1, m2, w_ab in double_records:
        if (p1, m1) not in singles or (p2, m2) not in singles:
            continue
        sh1, sh2 = shells[p1], shells[p2]
        # Keep only pairs involving at least one 1st- or 2nd-shell residue
        if sh1 == "distal" and sh2 == "distal":
            continue
        w_a = singles[(p1, m1)]
        w_b = singles[(p2, m2)]
        y_a = float(np.log10(max(w_a, 0.0) + pseudocount) - log_wt)
        y_b = float(np.log10(max(w_b, 0.0) + pseudocount) - log_wt)
        y_ab = float(np.log10(max(w_ab, 0.0) + pseudocount) - log_wt)
        rows.append((p1, p2, w1, w2, m1, m2, sh1, sh2, 0.0, y_a, y_b, y_ab))

    df = pd.DataFrame(
        rows,
        columns=[
            "pos_a",
            "pos_b",
            "wt_a",
            "wt_b",
            "mut_a",
            "mut_b",
            "shell_a",
            "shell_b",
            "y_wt",
            "y_a",
            "y_b",
            "y_ab",
        ],
    )
    df = orient_and_standardize(df, dataset_name="gb1", tau_del=tau_del, tau_rescue=tau_rescue)
    df = df.drop_duplicates(subset=["pos_a", "pos_b", "mut_a", "mut_b"]).reset_index(drop=True)

    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(seed)
        rescues = df[df["is_rescue"] == 1]
        non_rescues = df[df["is_rescue"] == 0]
        n_target_non = max_rows - len(rescues)
        if n_target_non <= 0:
            raise ValueError(f"max_rows={max_rows} is smaller than rescue count {len(rescues)}")

        # Stratified proportional sampling across shell_pair categories
        counts = non_rescues["shell_pair"].value_counts().sort_index()
        raw_alloc = counts / counts.sum() * n_target_non
        alloc = np.floor(raw_alloc).astype(int)
        remainder = n_target_non - int(alloc.sum())
        if remainder > 0:
            frac = (raw_alloc - alloc).sort_values(ascending=False)
            for sp in frac.index[:remainder]:
                alloc[sp] += 1

        sampled_parts = [rescues]
        for sp, n_take in alloc.items():
            grp = non_rescues[non_rescues["shell_pair"] == sp]
            idx = rng.choice(grp.index.to_numpy(), size=int(n_take), replace=False)
            sampled_parts.append(non_rescues.loc[np.sort(idx)])

        df = (
            pd.concat(sampled_parts, axis=0)
            .sort_values(["pos_a", "pos_b", "mut_a", "mut_b"])
            .reset_index(drop=True)
        )

    return df


def build_kras_raf1_dataset(
    block_paths: Iterable[Path],
    pdb_path: Path,
    tau_del: float = TAU_DEL,
    tau_rescue: float = KRAS_TAU_RESCUE,
    min_gain: float = KRAS_MIN_GAIN,
) -> pd.DataFrame:
    """Parse Weng et al. (Nature 2024) KRAS-RAF1 RBD bindingPCA blocks 1-3 from MaveDB.

    MaveDB scores (urn:mavedb:00000115-a-22, -25, -24) are DiMSum log-ratio binding
    fitness values normalized per block with WT = 0.0 and stop codons ~= -1.0.
    Single-mutant lookups are performed strictly within the same block to avoid
    cross-block batch shifts, and boundary overlaps are deduplicated by lowest SE.
    Variants with residues beyond 6VJJ (pos > 167, disordered C-terminal tail) are
    excluded because they lack 3D structural coordinates.
    """
    shells, _ = annotate_kras_shells(pdb_path)
    pos_to_wt_seen: Dict[int, str] = {}
    rows = []

    for block_path in block_paths:
        raw = pd.read_csv(block_path, usecols=["hgvs_pro", "score", "SE"])
        raw = raw.dropna(subset=["hgvs_pro", "score"])
        raw["SE"] = raw["SE"].fillna(np.inf).astype(float)

        singles: Dict[Tuple[int, str], float] = {}
        doubles = []
        for hgvs, score, se in zip(
            raw["hgvs_pro"].astype(str),
            raw["score"].astype(float),
            raw["SE"].astype(float),
        ):
            if "Ter" in hgvs or "*" in hgvs:
                continue
            m = _GB1_SINGLE_RE.match(hgvs)
            if m:
                wt_aa, pos, mut_aa = seq1(m.group(1)), int(m.group(2)), seq1(m.group(3))
                if mut_aa == wt_aa:
                    continue
                pos_to_wt_seen[pos] = wt_aa
                singles[(pos, mut_aa)] = score
                continue

            m = _GB1_DOUBLE_RE.match(hgvs)
            if m:
                w1, p1, m1 = seq1(m.group(1)), int(m.group(2)), seq1(m.group(3))
                w2, p2, m2 = seq1(m.group(4)), int(m.group(5)), seq1(m.group(6))
                if m1 == w1 or m2 == w2:
                    continue
                pos_to_wt_seen[p1] = w1
                pos_to_wt_seen[p2] = w2
                doubles.append((p1, p2, w1, w2, m1, m2, score, se))
                continue

            m = _GB1_DELINS_RE.match(hgvs)
            if m:
                w1, p1 = seq1(m.group(1)), int(m.group(2))
                w2, p2 = seq1(m.group(3)), int(m.group(4))
                m1, m2 = seq1(m.group(5)), seq1(m.group(6))
                if m1 == w1 or m2 == w2:
                    continue
                pos_to_wt_seen[p1] = w1
                pos_to_wt_seen[p2] = w2
                doubles.append((p1, p2, w1, w2, m1, m2, score, se))

        for p1, p2, w1, w2, m1, m2, y_ab, se_ab in doubles:
            if p1 not in shells or p2 not in shells:
                continue
            if (p1, m1) not in singles or (p2, m2) not in singles:
                continue
            y_a = singles[(p1, m1)]
            y_b = singles[(p2, m2)]
            rows.append((p1, p2, w1, w2, m1, m2, shells[p1], shells[p2], 0.0, y_a, y_b, y_ab, se_ab))

    # Re-verify every observed DMS WT amino acid within 1..167 against 6VJJ Chain A
    annotate_kras_shells(pdb_path, positions_to_wt={p: w for p, w in pos_to_wt_seen.items() if p in shells})

    raw_df = pd.DataFrame(
        rows,
        columns=[
            "pos_a",
            "pos_b",
            "wt_a",
            "wt_b",
            "mut_a",
            "mut_b",
            "shell_a",
            "shell_b",
            "y_wt",
            "y_a",
            "y_b",
            "y_ab",
            "se_ab",
        ],
    ).sort_values("se_ab", ascending=True, kind="mergesort")

    df = orient_and_standardize(
        raw_df.drop(columns=["se_ab"]),
        dataset_name="kras_raf1",
        tau_del=tau_del,
        tau_rescue=tau_rescue,
        min_gain=min_gain,
    )
    df = df.drop_duplicates(subset=["pos_a", "pos_b", "mut_a", "mut_b"], keep="first").reset_index(drop=True)
    return df


def get_protein_metadata(raw_dir: Path) -> Dict[str, dict]:
    """Return verified WT sequences, PDB mappings, and reference target coords for all proteins.

    Shared by Step 1 (shell annotation) and Step 3 (ESM-2 embeddings + 3D geometry).
    """
    raw_dir = Path(raw_dir)
    parser = PDBParser(QUIET=True)

    # 1. CTX-M-14 (1YLT Chain A)
    chain_ctxm = parser.get_structure("1YLT", str(raw_dir / "1YLT.pdb"))[0]["A"]
    res_ctxm = [r for r in chain_ctxm if r.id[0] == " "]
    seq_ctxm = "".join(seq1(r.resname) for r in res_ctxm)
    dms_to_seq_ctxm = {r.id[1]: idx for idx, r in enumerate(res_ctxm)}
    dms_to_pdb_ctxm = {r.id[1]: r.id[1] for r in res_ctxm}

    # 2. TrpB (8VHH Chain A)
    chain_trpb = parser.get_structure("8VHH", str(raw_dir / "8VHH.pdb"))[0]["A"]
    res_trpb = [r for r in chain_trpb if r.id[0] == " "]
    seq_trpb = "".join(seq1(r.resname) for r in res_trpb)
    dms_to_seq_trpb = {r.id[1]: idx for idx, r in enumerate(res_trpb)}
    dms_to_pdb_trpb = {r.id[1]: r.id[1] for r in res_trpb}

    # 3. GB1 (Olson et al. 55-aa sequence -> 1FCC Chain C pos 2..56)
    dms_to_seq_gb1 = {pos: pos - 1 for pos in range(1, len(GB1_WT_SEQ) + 1)}
    dms_to_pdb_gb1 = {pos: pos + 1 for pos in range(1, len(GB1_WT_SEQ) + 1)}

    # 4. KRAS (6VJJ Chain A pos 1..167, RAF1 RBD partner Chain B)
    kras_meta: Optional[dict] = None
    kras_pdb = raw_dir / "6VJJ.pdb"
    if kras_pdb.exists():
        chain_kras = parser.get_structure("6VJJ", str(kras_pdb))[0]["A"]
        res_kras = [r for r in chain_kras if r.id[0] == " " and r.id[1] >= 1]
        seq_kras = "".join(seq1(r.resname) for r in res_kras)
        dms_to_seq_kras = {r.id[1]: idx for idx, r in enumerate(res_kras)}
        dms_to_pdb_kras = {r.id[1]: r.id[1] for r in res_kras}
        kras_meta = {
            "wt_seq": seq_kras,
            "pdb_path": kras_pdb,
            "chain_id": "A",
            "partner_chain_id": "B",
            "dms_to_seq_idx": dms_to_seq_kras,
            "dms_to_pdb_resnum": dms_to_pdb_kras,
        }

    meta = {
        "ctxm14": {
            "wt_seq": seq_ctxm,
            "pdb_path": raw_dir / "1YLT.pdb",
            "chain_id": "A",
            "dms_to_seq_idx": dms_to_seq_ctxm,
            "dms_to_pdb_resnum": dms_to_pdb_ctxm,
        },
        "trpb": {
            "wt_seq": seq_trpb,
            "pdb_path": raw_dir / "8VHH.pdb",
            "chain_id": "A",
            "dms_to_seq_idx": dms_to_seq_trpb,
            "dms_to_pdb_resnum": dms_to_pdb_trpb,
        },
        "gb1": {
            "wt_seq": GB1_WT_SEQ,
            "pdb_path": raw_dir / "1FCC.pdb",
            "chain_id": "C",
            "partner_chain_id": "A",
            "dms_to_seq_idx": dms_to_seq_gb1,
            "dms_to_pdb_resnum": dms_to_pdb_gb1,
        },
    }
    if kras_meta is not None:
        meta["kras"] = kras_meta
    return meta


def prepare_all_datasets(
    raw_dir: Path,
    processed_dir: Path,
    skip_download: bool = False,
    force_download: bool = False,
    gb1_max_rows: int = GB1_MAX_ROWS,
    seed: int = RANDOM_SEED,
) -> Dict[str, Path]:
    """Download raw files (if needed), build all four standardized CSVs, and return their paths."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not skip_download:
        download_raw_data(raw_dir, force=force_download)

    outputs: Dict[str, Path] = {}

    builders = [
        (
            "ctxm14_amp",
            lambda: build_ctxm14_dataset(
                raw_dir / "DMS_doubles_amp.txt",
                raw_dir / "1YLT.pdb",
                dataset_name="ctxm14_amp",
            ),
        ),
        (
            "ctxm14_ctx",
            lambda: build_ctxm14_dataset(
                raw_dir / "DMS_doubles_ctx.txt",
                raw_dir / "1YLT.pdb",
                dataset_name="ctxm14_ctx",
            ),
        ),
        (
            "trpb",
            lambda: build_trpb_dataset(
                raw_dir / "trpb_fitness.csv",
                raw_dir / "8VHH.pdb",
            ),
        ),
        (
            "gb1",
            lambda: build_gb1_dataset(
                raw_dir / "gb1_mavedb_scores.csv",
                raw_dir / "1FCC.pdb",
                max_rows=gb1_max_rows,
                seed=seed,
            ),
        ),
        (
            "kras_raf1",
            lambda: build_kras_raf1_dataset(
                [
                    raw_dir / "kras_raf1_block1.csv",
                    raw_dir / "kras_raf1_block2.csv",
                    raw_dir / "kras_raf1_block3.csv",
                ],
                raw_dir / "6VJJ.pdb",
            ),
        ),
    ]

    for name, fn in builders:
        df = fn()
        out_path = processed_dir / f"{name}.csv"
        df.to_csv(out_path, index=False)
        outputs[name] = out_path
        logger.info("Saved %s (%d rows) -> %s", name, len(df), out_path)

    return outputs
