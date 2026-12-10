"""Frozen ESM-2 single-mutant delta embeddings and 3D pairwise structural features.

Extracts frozen ``facebook/esm2_t12_35M_UR50D`` residue embeddings ONCE on WT +
single mutants per protein (plus masked marginal log-likelihood ratios for the
Zero-Shot ESM-2 baseline) and caches tensors to ``data/cache/*.pt``. Also caches
3D pairwise PDB geometry tables (Cb-Cb distance, minimum heavy-atom distance,
active-site/interface distances, WT SASA, and one-hot shell_pair).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio.PDB import Chain, PDBParser, ShrakeRupley

from src.data_utils import (
    RANDOM_SEED,
    annotate_ctxm14_shells,
    annotate_gb1_shells,
    annotate_kras_shells,
    annotate_trpb_shells,
    get_protein_metadata,
)
from src.splits import DATASET_TO_PROTEIN

logger = logging.getLogger(__name__)

ESM2_MODEL_NAME: str = "facebook/esm2_t12_35M_UR50D"
AA_ALPHABET: str = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: Dict[str, int] = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}

SHELL_PAIRS: Tuple[str, ...] = (
    "1st-1st",
    "1st-2nd",
    "1st-distal",
    "2nd-2nd",
    "2nd-distal",
    "distal-distal",
)
SHELL_PAIR_TO_IDX: Dict[str, int] = {sp: idx for idx, sp in enumerate(SHELL_PAIRS)}

GEOM_FEATURE_NAMES: List[str] = [
    "cb_dist",
    "min_heavy_dist",
    "dist_site_a",
    "dist_site_b",
    "sasa_a",
    "sasa_b",
    *[f"shell_pair_{sp}" for sp in SHELL_PAIRS],
]

PHYSICOCHEM_FEATURE_NAMES: List[str] = [
    "delta_vol_a",
    "delta_charge_a",
    "delta_hydro_a",
    "delta_vol_b",
    "delta_charge_b",
    "delta_hydro_b",
]

PHYS_INTERACTION_FEATURE_NAMES: List[str] = [
    *PHYSICOCHEM_FEATURE_NAMES,
    "delta_vol_prod",
    "delta_charge_prod",
    "delta_hydro_prod",
]

SINGLE_CONTEXT_FEATURE_NAMES: List[str] = [
    "y_a_norm",
    "y_b_norm",
    "y_add_norm",
    "y_min_norm",
    "y_max_norm",
]

ONEHOT_AA_FEATURE_NAMES: List[str] = (
    [f"wt_a_{aa}" for aa in AA_ALPHABET]
    + [f"mut_a_{aa}" for aa in AA_ALPHABET]
    + [f"wt_b_{aa}" for aa in AA_ALPHABET]
    + [f"mut_b_{aa}" for aa in AA_ALPHABET]
)

TABULAR_FEATURE_NAMES: List[str] = (
    ONEHOT_AA_FEATURE_NAMES + PHYSICOCHEM_FEATURE_NAMES + GEOM_FEATURE_NAMES
)

# Zamyatnin (1972) amino-acid volumes (A^3)
AA_VOLUME: Dict[str, float] = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}

# Physiological side-chain charge at pH 7.4
AA_CHARGE: Dict[str, float] = {
    "A": 0.0, "R": 1.0, "N": 0.0, "D": -1.0, "C": 0.0,
    "Q": 0.0, "E": -1.0, "G": 0.0, "H": 0.1, "I": 0.0,
    "L": 0.0, "K": 1.0, "M": 0.0, "F": 0.0, "P": 0.0,
    "S": 0.0, "T": 0.0, "W": 0.0, "Y": 0.0, "V": 0.0,
}

# Kyte-Doolittle (1982) hydropathy index
AA_HYDROPATHY: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def select_device(prefer_mps: bool = True) -> torch.device:
    """Return Apple Silicon MPS device if available, else CPU."""
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# ---------------------------------------------------------------------------
# 3D Pairwise Structural Geometry & WT SASA
# ---------------------------------------------------------------------------


def _cb_or_ca_coord(residue) -> np.ndarray:
    """Return C-beta coordinates (or C-alpha for Glycine / fallback)."""
    if residue.resname != "GLY" and "CB" in residue:
        return np.asarray(residue["CB"].get_coord(), dtype=np.float64)
    if "CA" in residue:
        return np.asarray(residue["CA"].get_coord(), dtype=np.float64)
    raise KeyError(f"Residue {residue.id} missing both CB and CA atoms")


def _residue_heavy_coords(residue) -> np.ndarray:
    coords = [
        a.get_coord()
        for a in residue.get_atoms()
        if getattr(a, "element", "").strip().upper() != "H"
    ]
    if not coords:
        raise ValueError(f"Residue {residue.id} has no heavy atoms")
    return np.asarray(coords, dtype=np.float64)


def compute_monomer_sasa(pdb_path: Path, chain_id: str) -> Dict[int, float]:
    """Compute per-residue wild-type SASA (A^2) on standard polymer atoms only.

    Strips waters and heteroatoms (e.g., crystallographic sulfates) into a clean
    monomer chain before running BioPython's Shrake-Rupley algorithm.
    """
    parser = PDBParser(QUIET=True)
    orig_chain = parser.get_structure(pdb_path.stem, str(pdb_path))[0][chain_id]
    clean_chain = Chain.Chain(chain_id)
    for res in orig_chain:
        if res.id[0] == " ":
            clean_chain.add(res.copy())

    sr = ShrakeRupley()
    sr.compute(clean_chain, level="R")
    sasa_by_pdb_resnum: Dict[int, float] = {}
    for res in clean_chain:
        val = float(res.sasa)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite SASA for {pdb_path.name} chain {chain_id} res {res.id[1]}")
        sasa_by_pdb_resnum[int(res.id[1])] = val
    return sasa_by_pdb_resnum


def extract_and_cache_geometry_for_protein(
    protein: str,
    dfs: Sequence[pd.DataFrame],
    raw_dir: Path,
    cache_dir: Path,
    force: bool = False,
) -> Tuple[Path, Path]:
    """Compute and cache 3D pairwise geometry features for all observed residue pairs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = cache_dir / f"{protein}_geom.pt"
    csv_path = cache_dir / f"{protein}_geom.csv"

    if pt_path.exists() and csv_path.exists() and not force:
        logger.info("Using cached geometry for %s: %s", protein, pt_path)
        return pt_path, csv_path

    meta = get_protein_metadata(raw_dir)[protein]
    pdb_path: Path = meta["pdb_path"]
    chain_id: str = meta["chain_id"]
    dms_to_pdb: Dict[int, int] = meta["dms_to_pdb_resnum"]

    # Active-site / interface distances from Step 1 verified annotators
    if protein == "ctxm14":
        shells, site_dists = annotate_ctxm14_shells(pdb_path)
    elif protein == "trpb":
        shells, site_dists = annotate_trpb_shells(pdb_path)
    elif protein == "gb1":
        shells, site_dists = annotate_gb1_shells(pdb_path)
    elif protein == "kras":
        shells, site_dists = annotate_kras_shells(pdb_path)
    else:
        raise ValueError(f"Unknown protein: {protein}")

    sasa_pdb = compute_monomer_sasa(pdb_path, chain_id)
    sasa_dms = {dms_pos: sasa_pdb[pdb_pos] for dms_pos, pdb_pos in dms_to_pdb.items()}

    parser = PDBParser(QUIET=True)
    chain = parser.get_structure(pdb_path.stem, str(pdb_path))[0][chain_id]
    pdb_res_map = {int(r.id[1]): r for r in chain if r.id[0] == " "}

    # Precompute coordinates for all DMS positions present in dfs
    observed_pairs: set[Tuple[int, int, str]] = set()
    for df in dfs:
        for pa, pb, sp in zip(
            df["pos_a"].astype(int), df["pos_b"].astype(int), df["shell_pair"].astype(str)
        ):
            observed_pairs.add((pa, pb, sp))

    unique_positions = sorted({p for pa, pb, _ in observed_pairs for p in (pa, pb)})
    cb_coords = {p: _cb_or_ca_coord(pdb_res_map[dms_to_pdb[p]]) for p in unique_positions}
    heavy_coords = {p: _residue_heavy_coords(pdb_res_map[dms_to_pdb[p]]) for p in unique_positions}

    pair_keys: List[Tuple[int, int]] = []
    feat_rows: List[List[float]] = []
    csv_records: List[Dict[str, object]] = []

    for pa, pb, sp in sorted(observed_pairs):
        cb_dist = float(np.linalg.norm(cb_coords[pa] - cb_coords[pb]))
        diff = heavy_coords[pa][:, None, :] - heavy_coords[pb][None, :, :]
        min_heavy = float(np.linalg.norm(diff, axis=-1).min())
        da = float(site_dists[pa])
        db = float(site_dists[pb])
        sa = float(sasa_dms[pa])
        sb = float(sasa_dms[pb])

        # Verify shell_pair consistency with Step 1
        expected_sp = f"{shells[pa]}-{shells[pb]}"
        if expected_sp != sp:
            raise ValueError(
                f"Shell pair mismatch for {protein} ({pa}, {pb}): df={sp}, pdb={expected_sp}"
            )

        onehot_sp = [1.0 if sp == cand else 0.0 for cand in SHELL_PAIRS]
        vec = [cb_dist, min_heavy, da, db, sa, sb, *onehot_sp]
        pair_keys.append((pa, pb))
        feat_rows.append(vec)

        rec: Dict[str, object] = {"protein": protein, "pos_a": pa, "pos_b": pb, "shell_pair": sp}
        for fname, fval in zip(GEOM_FEATURE_NAMES, vec):
            rec[fname] = fval
        csv_records.append(rec)

    geom_tensor = torch.tensor(feat_rows, dtype=torch.float32)
    assert torch.isfinite(geom_tensor).all(), f"Non-finite geometry features for {protein}"

    pair_to_idx = {pair: idx for idx, pair in enumerate(pair_keys)}
    payload = {
        "protein": protein,
        "feature_names": list(GEOM_FEATURE_NAMES),
        "pair_keys": pair_keys,
        "pair_to_idx": pair_to_idx,
        "features": geom_tensor,
        "site_distances": {int(p): float(site_dists[p]) for p in unique_positions},
        "sasa": {int(p): float(sasa_dms[p]) for p in unique_positions},
    }
    torch.save(payload, pt_path)
    pd.DataFrame(csv_records).to_csv(csv_path, index=False)
    logger.info(
        "Cached 3D geometry for %s: %d pairs x %d features -> %s",
        protein,
        geom_tensor.shape[0],
        geom_tensor.shape[1],
        pt_path,
    )
    return pt_path, csv_path


# ---------------------------------------------------------------------------
# Frozen ESM-2 Single-Mutant Delta Embeddings + Masked Marginal LLRs
# ---------------------------------------------------------------------------


def collect_single_mutants(dfs: Sequence[pd.DataFrame]) -> Tuple[Dict[int, str], List[Tuple[int, str]]]:
    """Collect sorted unique single mutants (pos, mut_aa) and WT map from datasets."""
    pos_to_wt: Dict[int, str] = {}
    mut_set: set[Tuple[int, str]] = set()
    for df in dfs:
        for pa, wa, ma in zip(df["pos_a"].astype(int), df["wt_a"], df["mut_a"]):
            pos_to_wt[pa] = str(wa)
            mut_set.add((pa, str(ma)))
        for pb, wb, mb in zip(df["pos_b"].astype(int), df["wt_b"], df["mut_b"]):
            pos_to_wt[pb] = str(wb)
            mut_set.add((pb, str(mb)))
    return pos_to_wt, sorted(mut_set)


def load_esm2_model(
    model_name: str = ESM2_MODEL_NAME,
    device: Optional[torch.device] = None,
):
    """Load frozen ESM-2 tokenizer and EsmForMaskedLM model."""
    from transformers import AutoTokenizer, EsmForMaskedLM

    if device is None:
        device = select_device()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = EsmForMaskedLM.from_pretrained(model_name)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)
    return tokenizer, model, device


def extract_and_cache_esm2_for_protein(
    protein: str,
    dfs: Sequence[pd.DataFrame],
    raw_dir: Path,
    cache_dir: Path,
    tokenizer=None,
    model=None,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    force: bool = False,
) -> Path:
    """Extract and cache frozen ESM-2 delta embeddings (WT + single mutants only) and LLRs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = cache_dir / f"{protein}_esm2.pt"

    if pt_path.exists() and not force:
        logger.info("Using cached ESM-2 embeddings for %s: %s", protein, pt_path)
        return pt_path

    if tokenizer is None or model is None:
        tokenizer, model, device = load_esm2_model(device=device)
    elif device is None:
        device = next(model.parameters()).device

    meta = get_protein_metadata(raw_dir)[protein]
    wt_seq: str = meta["wt_seq"]
    dms_to_seq_idx: Dict[int, int] = meta["dms_to_seq_idx"]
    seq_len = len(wt_seq)

    pos_to_wt, single_muts = collect_single_mutants(dfs)
    for pos, expected_wt in pos_to_wt.items():
        seq_idx = dms_to_seq_idx[pos]
        if wt_seq[seq_idx] != expected_wt:
            raise ValueError(
                f"WT sequence mismatch for {protein} pos {pos}: "
                f"DMS={expected_wt}, wt_seq[{seq_idx}]={wt_seq[seq_idx]}"
            )

    t0 = time.perf_counter()
    with torch.inference_mode():
        # 1. Wild-type per-residue hidden states
        wt_inputs = tokenizer(wt_seq, return_tensors="pt").to(device)
        wt_out = model(**wt_inputs, output_hidden_states=True)
        # Strip BOS (index 0) and EOS (index seq_len + 1)
        wt_emb = wt_out.hidden_states[-1][0, 1 : seq_len + 1, :].detach().cpu().to(torch.float32)
        embed_dim = int(wt_emb.shape[-1])
        assert wt_emb.shape == (seq_len, embed_dim)
        assert torch.isfinite(wt_emb).all(), f"Non-finite WT embeddings for {protein}"

        # 2. Single-mutant delta embeddings: delta_h_i = h_i^mut - h_i^WT
        mut_seqs: List[str] = []
        mut_seq_indices: List[int] = []
        for pos, mut_aa in single_muts:
            s_idx = dms_to_seq_idx[pos]
            seq_chars = list(wt_seq)
            seq_chars[s_idx] = mut_aa
            mut_seqs.append("".join(seq_chars))
            mut_seq_indices.append(s_idx)

        delta_h_chunks: List[torch.Tensor] = []
        for start in range(0, len(mut_seqs), batch_size):
            batch_seqs = mut_seqs[start : start + batch_size]
            batch_idxs = mut_seq_indices[start : start + batch_size]
            enc = tokenizer(batch_seqs, return_tensors="pt", padding=False).to(device)
            out = model(**enc, output_hidden_states=True)
            last_h = out.hidden_states[-1].detach().cpu().to(torch.float32)
            # Extract embedding at each mutant's mutated residue (offset +1 for BOS token)
            b_range = torch.arange(len(batch_seqs), dtype=torch.long)
            tok_idxs = torch.tensor([idx + 1 for idx in batch_idxs], dtype=torch.long)
            h_mut = last_h[b_range, tok_idxs, :]
            h_wt_at_pos = wt_emb[torch.tensor(batch_idxs, dtype=torch.long), :]
            delta_h_chunks.append(h_mut - h_wt_at_pos)

        delta_h = torch.cat(delta_h_chunks, dim=0)
        assert delta_h.shape == (len(single_muts), embed_dim)
        assert torch.isfinite(delta_h).all(), f"Non-finite delta_h for {protein}"

        # 3. Masked marginal log-likelihood ratios for Zero-Shot ESM-2 baseline
        unique_positions = sorted(pos_to_wt.keys())
        aa_tok_ids = {aa: tokenizer.convert_tokens_to_ids(aa) for aa in AA_ALPHABET}
        mask_tok_id = tokenizer.mask_token_id
        wt_input_ids = wt_inputs["input_ids"][0]  # shape (seq_len + 2,)

        masked_llr: Dict[Tuple[int, str], float] = {}
        for start in range(0, len(unique_positions), batch_size):
            pos_batch = unique_positions[start : start + batch_size]
            masked_batch = wt_input_ids.unsqueeze(0).repeat(len(pos_batch), 1).clone()
            tok_positions = []
            for row_i, pos in enumerate(pos_batch):
                t_pos = dms_to_seq_idx[pos] + 1
                masked_batch[row_i, t_pos] = mask_tok_id
                tok_positions.append(t_pos)

            logits = model(input_ids=masked_batch.to(device)).logits.detach().cpu().to(torch.float32)
            for row_i, (pos, t_pos) in enumerate(zip(pos_batch, tok_positions)):
                log_probs = F.log_softmax(logits[row_i, t_pos, :], dim=-1)
                wt_aa = pos_to_wt[pos]
                lp_wt = float(log_probs[aa_tok_ids[wt_aa]])
                for aa in AA_ALPHABET:
                    if aa == wt_aa:
                        continue
                    val = float(log_probs[aa_tok_ids[aa]] - lp_wt)
                    assert np.isfinite(val), f"Non-finite LLR for {protein} {pos}{aa}"
                    masked_llr[(pos, aa)] = val

    elapsed = time.perf_counter() - t0
    mut_key_to_idx = {key: idx for idx, key in enumerate(single_muts)}
    payload = {
        "protein": protein,
        "model_name": ESM2_MODEL_NAME,
        "wt_seq": wt_seq,
        "embed_dim": embed_dim,
        "wt_embeddings": wt_emb,
        "mut_keys": single_muts,
        "mut_key_to_idx": mut_key_to_idx,
        "delta_h": delta_h,
        "masked_llr": masked_llr,
        "extraction_seconds": elapsed,
        "device": str(device),
    }
    torch.save(payload, pt_path)
    logger.info(
        "Cached ESM-2 for %s on %s in %.2fs: wt=%s, delta_h=%s, masked_llr=%d entries -> %s",
        protein,
        device,
        elapsed,
        tuple(wt_emb.shape),
        tuple(delta_h.shape),
        len(masked_llr),
        pt_path,
    )
    return pt_path


def extract_and_cache_virtual_2nd_shell_for_protein(
    protein: str,
    raw_dir: Path,
    cache_dir: Path,
    tokenizer=None,
    model=None,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
    force: bool = False,
) -> Path:
    """Cache frozen ESM-2 delta embeddings & 3D geometry for ALL PDB 2nd-shell sites x 19 AAs.

    Reuses already-cached single-mutant embeddings from ``{protein}_esm2.pt`` whenever
    available and computes only the unmeasured PDB 2nd-shell positions (e.g., 40 novel
    2nd-shell positions in CTX-M-14 and 46 in TrpB), plus complete 1st-to-2nd shell 3D
    pairwise geometry. Leaves the primary benchmark caches untouched.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pt_path = cache_dir / f"{protein}_virtual_2nd_shell.pt"

    if pt_path.exists() and not force:
        logger.info("Using cached virtual 2nd-shell features for %s: %s", protein, pt_path)
        return pt_path

    esm_base_path = cache_dir / f"{protein}_esm2.pt"
    if not esm_base_path.exists():
        raise FileNotFoundError(
            f"Missing base ESM-2 cache {esm_base_path}. Run scripts/cache_embeddings.py first."
        )
    base_esm = torch.load(esm_base_path, map_location="cpu", weights_only=False)
    wt_emb: torch.Tensor = base_esm["wt_embeddings"]
    embed_dim = int(base_esm["embed_dim"])
    base_mut_map: Dict[Tuple[int, str], int] = base_esm["mut_key_to_idx"]
    base_dh: torch.Tensor = base_esm["delta_h"]
    base_llr: Dict[Tuple[int, str], float] = base_esm["masked_llr"]

    meta = get_protein_metadata(raw_dir)[protein]
    pdb_path: Path = meta["pdb_path"]
    chain_id: str = meta["chain_id"]
    wt_seq: str = meta["wt_seq"]
    dms_to_seq_idx: Dict[int, int] = meta["dms_to_seq_idx"]
    dms_to_pdb: Dict[int, int] = meta["dms_to_pdb_resnum"]

    if protein == "ctxm14":
        shells, site_dists = annotate_ctxm14_shells(pdb_path)
    elif protein == "trpb":
        shells, site_dists = annotate_trpb_shells(pdb_path)
    elif protein == "gb1":
        shells, site_dists = annotate_gb1_shells(pdb_path)
    elif protein == "kras":
        shells, site_dists = annotate_kras_shells(pdb_path)
    else:
        raise ValueError(f"Unknown protein: {protein}")

    first_shell_positions = sorted(int(p) for p, s in shells.items() if s == "1st")
    second_shell_positions = sorted(int(p) for p, s in shells.items() if s == "2nd")
    second_shell_wt = {p: wt_seq[dms_to_seq_idx[p]] for p in second_shell_positions}

    all_2nd_muts: List[Tuple[int, str]] = [
        (p, aa)
        for p in second_shell_positions
        for aa in AA_ALPHABET
        if aa != second_shell_wt[p]
    ]
    missing_muts = [k for k in all_2nd_muts if k not in base_mut_map]
    missing_llr_positions = sorted({p for p, aa in all_2nd_muts if (p, aa) not in base_llr})

    t0 = time.perf_counter()
    new_dh_map: Dict[Tuple[int, str], torch.Tensor] = {}
    new_llr_map: Dict[Tuple[int, str], float] = {}

    if missing_muts or missing_llr_positions:
        if tokenizer is None or model is None:
            tokenizer, model, device = load_esm2_model(device=device)
        elif device is None:
            device = next(model.parameters()).device

        with torch.inference_mode():
            if missing_muts:
                mut_seqs: List[str] = []
                mut_seq_indices: List[int] = []
                for pos, mut_aa in missing_muts:
                    s_idx = dms_to_seq_idx[pos]
                    seq_chars = list(wt_seq)
                    seq_chars[s_idx] = mut_aa
                    mut_seqs.append("".join(seq_chars))
                    mut_seq_indices.append(s_idx)

                dh_chunks: List[torch.Tensor] = []
                for start in range(0, len(mut_seqs), batch_size):
                    batch_seqs = mut_seqs[start : start + batch_size]
                    batch_idxs = mut_seq_indices[start : start + batch_size]
                    enc = tokenizer(batch_seqs, return_tensors="pt", padding=False).to(device)
                    out = model(**enc, output_hidden_states=True)
                    last_h = out.hidden_states[-1].detach().cpu().to(torch.float32)
                    b_range = torch.arange(len(batch_seqs), dtype=torch.long)
                    tok_idxs = torch.tensor([idx + 1 for idx in batch_idxs], dtype=torch.long)
                    h_mut = last_h[b_range, tok_idxs, :]
                    h_wt_at_pos = wt_emb[torch.tensor(batch_idxs, dtype=torch.long), :]
                    dh_chunks.append(h_mut - h_wt_at_pos)

                computed_dh = torch.cat(dh_chunks, dim=0)
                assert torch.isfinite(computed_dh).all(), f"Non-finite virtual delta_h for {protein}"
                for idx_m, key in enumerate(missing_muts):
                    new_dh_map[key] = computed_dh[idx_m]

            if missing_llr_positions:
                wt_inputs = tokenizer(wt_seq, return_tensors="pt").to(device)
                wt_input_ids = wt_inputs["input_ids"][0]
                aa_tok_ids = {aa: tokenizer.convert_tokens_to_ids(aa) for aa in AA_ALPHABET}
                mask_tok_id = tokenizer.mask_token_id
                for start in range(0, len(missing_llr_positions), batch_size):
                    pos_batch = missing_llr_positions[start : start + batch_size]
                    masked_batch = wt_input_ids.unsqueeze(0).repeat(len(pos_batch), 1).clone()
                    tok_positions = []
                    for row_i, pos in enumerate(pos_batch):
                        t_pos = dms_to_seq_idx[pos] + 1
                        masked_batch[row_i, t_pos] = mask_tok_id
                        tok_positions.append(t_pos)
                    logits = model(input_ids=masked_batch.to(device)).logits.detach().cpu().to(torch.float32)
                    for row_i, (pos, t_pos) in enumerate(zip(pos_batch, tok_positions)):
                        log_probs = F.log_softmax(logits[row_i, t_pos, :], dim=-1)
                        wt_aa = second_shell_wt[pos]
                        lp_wt = float(log_probs[aa_tok_ids[wt_aa]])
                        for aa in AA_ALPHABET:
                            if aa == wt_aa:
                                continue
                            val = float(log_probs[aa_tok_ids[aa]] - lp_wt)
                            assert np.isfinite(val), f"Non-finite virtual LLR for {protein} {pos}{aa}"
                            new_llr_map[(pos, aa)] = val

    # Assemble complete 2nd-shell delta_h tensor and masked_llr dict
    dh_rows: List[torch.Tensor] = []
    llr_all: Dict[Tuple[int, str], float] = {}
    for key in all_2nd_muts:
        if key in base_mut_map:
            dh_rows.append(base_dh[base_mut_map[key]])
        else:
            dh_rows.append(new_dh_map[key])
        llr_all[key] = float(base_llr[key]) if key in base_llr else float(new_llr_map[key])

    delta_h_2nd = torch.stack(dh_rows, dim=0).to(torch.float32)
    assert delta_h_2nd.shape == (len(all_2nd_muts), embed_dim)
    assert torch.isfinite(delta_h_2nd).all(), f"Non-finite assembled virtual delta_h for {protein}"

    # Complete 1st-to-2nd shell 3D pairwise geometry
    sasa_pdb = compute_monomer_sasa(pdb_path, chain_id)
    sasa_dms = {dms_pos: sasa_pdb[pdb_pos] for dms_pos, pdb_pos in dms_to_pdb.items()}

    parser = PDBParser(QUIET=True)
    chain = parser.get_structure(pdb_path.stem, str(pdb_path))[0][chain_id]
    pdb_res_map = {int(r.id[1]): r for r in chain if r.id[0] == " "}

    all_shell_positions = sorted(set(first_shell_positions) | set(second_shell_positions))
    cb_coords = {p: _cb_or_ca_coord(pdb_res_map[dms_to_pdb[p]]) for p in all_shell_positions}
    heavy_coords = {p: _residue_heavy_coords(pdb_res_map[dms_to_pdb[p]]) for p in all_shell_positions}

    onehot_1st_2nd = [1.0 if cand == "1st-2nd" else 0.0 for cand in SHELL_PAIRS]
    pair_keys: List[Tuple[int, int]] = []
    geom_rows: List[List[float]] = []
    for pa in first_shell_positions:
        for pb in second_shell_positions:
            cb_dist = float(np.linalg.norm(cb_coords[pa] - cb_coords[pb]))
            diff = heavy_coords[pa][:, None, :] - heavy_coords[pb][None, :, :]
            min_heavy = float(np.linalg.norm(diff, axis=-1).min())
            vec = [
                cb_dist,
                min_heavy,
                float(site_dists[pa]),
                float(site_dists[pb]),
                float(sasa_dms[pa]),
                float(sasa_dms[pb]),
                *onehot_1st_2nd,
            ]
            pair_keys.append((pa, pb))
            geom_rows.append(vec)

    geom_tensor = torch.tensor(geom_rows, dtype=torch.float32)
    assert torch.isfinite(geom_tensor).all(), f"Non-finite virtual 3D geometry for {protein}"

    elapsed = time.perf_counter() - t0
    payload = {
        "protein": protein,
        "model_name": ESM2_MODEL_NAME,
        "wt_seq": wt_seq,
        "embed_dim": embed_dim,
        "first_shell_positions": first_shell_positions,
        "second_shell_positions": second_shell_positions,
        "second_shell_wt": second_shell_wt,
        "mut_keys": all_2nd_muts,
        "mut_key_to_idx": {k: idx for idx, k in enumerate(all_2nd_muts)},
        "delta_h": delta_h_2nd,
        "masked_llr": llr_all,
        "pair_keys": pair_keys,
        "pair_to_idx": {pair: idx for idx, pair in enumerate(pair_keys)},
        "geom_features": geom_tensor,
        "n_reused_muts": len(all_2nd_muts) - len(missing_muts),
        "n_computed_muts": len(missing_muts),
        "extraction_seconds": elapsed,
    }
    torch.save(payload, pt_path)
    logger.info(
        "Cached virtual 2nd-shell for %s in %.2fs: %d 2nd-shell sites (%d muts: %d reused, %d new), "
        "%d 1st-2nd pairs -> %s",
        protein,
        elapsed,
        len(second_shell_positions),
        len(all_2nd_muts),
        len(all_2nd_muts) - len(missing_muts),
        len(missing_muts),
        len(pair_keys),
        pt_path,
    )
    return pt_path


# ---------------------------------------------------------------------------
# Fast Vectorized Feature Loading for Training / Evaluation
# ---------------------------------------------------------------------------


@dataclass
class FeatureBundle:
    """Aligned feature arrays for a DataFrame of double mutants (single or multi-protein)."""

    delta_h_a: np.ndarray  # (N, 480) float32
    delta_h_b: np.ndarray  # (N, 480) float32
    geom: np.ndarray  # (N, 12) float32
    tabular: np.ndarray  # (N, 98) float32 (80 one-hot AA + 6 physiochem + 12 geom)
    zero_shot_llr_a: np.ndarray  # (N,) float32
    zero_shot_llr_b: np.ndarray  # (N,) float32
    zero_shot_llr_sum: np.ndarray  # (N,) float32
    phys: Optional[np.ndarray] = None  # (N, 9) float32 fold-invariant biophysical deltas + products

    def __post_init__(self) -> None:
        if self.phys is None:
            # Backward-compatible derivation from tabular[:, 80:86] when constructed in tests
            if self.tabular.shape[1] >= 86:
                raw_phys = self.tabular[:, 80:86].astype(np.float32)
                dva = raw_phys[:, 0] / 100.0
                dca = raw_phys[:, 1]
                dha = raw_phys[:, 2] / 5.0
                dvb = raw_phys[:, 3] / 100.0
                dcb = raw_phys[:, 4]
                dhb = raw_phys[:, 5] / 5.0
                self.phys = np.column_stack(
                    [dva, dca, dha, dvb, dcb, dhb, dva * dvb, dca * dcb, dha * dhb]
                ).astype(np.float32)
            else:
                self.phys = np.zeros((len(self.delta_h_a), 9), dtype=np.float32)

    def verify_finite(self) -> None:
        for name, arr in [
            ("delta_h_a", self.delta_h_a),
            ("delta_h_b", self.delta_h_b),
            ("geom", self.geom),
            ("tabular", self.tabular),
            ("phys", self.phys),
            ("zero_shot_llr_a", self.zero_shot_llr_a),
            ("zero_shot_llr_b", self.zero_shot_llr_b),
            ("zero_shot_llr_sum", self.zero_shot_llr_sum),
        ]:
            if arr is None or not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values detected in FeatureBundle.{name}")


def compute_single_mutant_floor_span(df: pd.DataFrame, quantile: float = 0.02) -> float:
    """Compute zero-leakage assay dynamic range from WT (0) down to the single-mutant floor.

    Uses strictly unique single-mutant scores (``y_a``, ``y_b``, ``y_wt``) and NEVER
    reads ``y_ab`` or ``delta_epi``. Normalizing fitness by this span maps WT -> 0.0
    and dead/floor single mutants -> -1.0 consistently across heterogeneous assays.
    """
    singles: Dict[Tuple[int, str], float] = {}
    y_wt = df["y_wt"].to_numpy(dtype=np.float64)
    for pos_col, mut_col, y_col in [("pos_a", "mut_a", "y_a"), ("pos_b", "mut_b", "y_b")]:
        for p, m, y, w in zip(
            df[pos_col].astype(int),
            df[mut_col].astype(str),
            df[y_col].to_numpy(dtype=np.float64),
            y_wt,
        ):
            singles[(int(p), str(m))] = float(y - w)
    vals = np.fromiter(singles.values(), dtype=np.float64)
    if len(vals) == 0:
        return 1.0
    span = abs(float(np.quantile(vals, quantile)))
    if span < 1e-3:
        span = float(np.std(vals))
    return span if span > 1e-3 else 1.0


def compute_single_mutant_context(
    df: pd.DataFrame,
    span_by_dataset: Optional[Mapping[str, float]] = None,
    default_span: float = 1.0,
) -> np.ndarray:
    """Build 5-dim monotonically non-decreasing floor-normalized single-mutant features.

    Columns: ``[y_a_norm, y_b_norm, y_a_norm + y_b_norm, min(y_a, y_b), max(y_a, y_b)]``.
    """
    if span_by_dataset is not None and "dataset" in df.columns:
        spans = (
            df["dataset"]
            .astype(str)
            .map(lambda d: float(span_by_dataset.get(d, default_span)))
            .to_numpy(dtype=np.float64)
        )
    else:
        spans = np.full(len(df), float(default_span), dtype=np.float64)
    spans = np.where(spans < 1e-6, 1.0, spans)

    y_wt = df["y_wt"].to_numpy(dtype=np.float64)
    ya = (df["y_a"].to_numpy(dtype=np.float64) - y_wt) / spans
    yb = (df["y_b"].to_numpy(dtype=np.float64) - y_wt) / spans
    return np.column_stack(
        [ya, yb, ya + yb, np.minimum(ya, yb), np.maximum(ya, yb)]
    ).astype(np.float32)


def compute_tabular_aa_features(df: pd.DataFrame) -> np.ndarray:
    """Build 80-dim one-hot AA encodings + 6-dim physicochemical deltas (N, 86)."""
    n = len(df)
    onehot = np.zeros((n, 80), dtype=np.float32)
    row_idx = np.arange(n)

    for block, col in enumerate(["wt_a", "mut_a", "wt_b", "mut_b"]):
        aa_idxs = np.fromiter((AA_TO_IDX[a] for a in df[col].astype(str)), dtype=np.int64, count=n)
        onehot[row_idx, block * 20 + aa_idxs] = 1.0

    def _delta(prop_map: Mapping[str, float], wt_col: str, mut_col: str) -> np.ndarray:
        w = np.fromiter((prop_map[a] for a in df[wt_col].astype(str)), dtype=np.float32, count=n)
        m = np.fromiter((prop_map[a] for a in df[mut_col].astype(str)), dtype=np.float32, count=n)
        return m - w

    phys = np.column_stack(
        [
            _delta(AA_VOLUME, "wt_a", "mut_a"),
            _delta(AA_CHARGE, "wt_a", "mut_a"),
            _delta(AA_HYDROPATHY, "wt_a", "mut_a"),
            _delta(AA_VOLUME, "wt_b", "mut_b"),
            _delta(AA_CHARGE, "wt_b", "mut_b"),
            _delta(AA_HYDROPATHY, "wt_b", "mut_b"),
        ]
    ).astype(np.float32)
    return np.concatenate([onehot, phys], axis=1)


class FeatureStore:
    """In-memory loader for cached ESM-2 and 3D geometry tensors (zero recomputation)."""

    def __init__(self, cache_dir: Path = Path("data/cache")) -> None:
        self.cache_dir = Path(cache_dir)
        self._esm2: Dict[str, dict] = {}
        self._geom: Dict[str, dict] = {}
        self._virtual: Dict[str, dict] = {}

    def _get_esm2(self, protein: str) -> dict:
        if protein not in self._esm2:
            path = self.cache_dir / f"{protein}_esm2.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing ESM-2 cache {path}. Run scripts/cache_embeddings.py first."
                )
            self._esm2[protein] = torch.load(path, map_location="cpu", weights_only=False)
        return self._esm2[protein]

    def _get_geom(self, protein: str) -> dict:
        if protein not in self._geom:
            path = self.cache_dir / f"{protein}_geom.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing geometry cache {path}. Run scripts/cache_embeddings.py first."
                )
            self._geom[protein] = torch.load(path, map_location="cpu", weights_only=False)
        return self._geom[protein]

    def has_virtual_2nd_shell(self, protein: str) -> bool:
        return (self.cache_dir / f"{protein}_virtual_2nd_shell.pt").exists()

    def get_virtual_2nd_shell(self, protein: str) -> dict:
        if protein not in self._virtual:
            path = self.cache_dir / f"{protein}_virtual_2nd_shell.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing virtual 2nd-shell cache {path}. Run scripts/cache_virtual_screen.py first."
                )
            self._virtual[protein] = torch.load(path, map_location="cpu", weights_only=False)
        return self._virtual[protein]

    def build_features(self, df: pd.DataFrame) -> FeatureBundle:
        """Assemble aligned ESM-2 delta embeddings, 3D geometry, tabular, and zero-shot LLRs."""
        n = len(df)
        first_prot = DATASET_TO_PROTEIN[str(df["dataset"].iloc[0])]
        embed_dim = int(self._get_esm2(first_prot)["embed_dim"])
        geom_dim = len(GEOM_FEATURE_NAMES)

        delta_h_a = np.empty((n, embed_dim), dtype=np.float32)
        delta_h_b = np.empty((n, embed_dim), dtype=np.float32)
        geom = np.empty((n, geom_dim), dtype=np.float32)
        llr_a = np.empty(n, dtype=np.float32)
        llr_b = np.empty(n, dtype=np.float32)

        df_reset = df.reset_index(drop=True)
        proteins = df_reset["dataset"].astype(str).map(DATASET_TO_PROTEIN)

        for protein, grp in df_reset.groupby(proteins, sort=False):
            prot_str = str(protein)
            idxs = grp.index.to_numpy()
            esm_cache = self._get_esm2(prot_str)
            geom_cache = self._get_geom(prot_str)

            dh_mat: np.ndarray = esm_cache["delta_h"].numpy()
            mut_map: Dict[Tuple[int, str], int] = esm_cache["mut_key_to_idx"]
            llr_map: Dict[Tuple[int, str], float] = esm_cache["masked_llr"]

            geom_mat: np.ndarray = geom_cache["features"].numpy()
            pair_map: Dict[Tuple[int, int], int] = geom_cache["pair_to_idx"]

            pa_list = grp["pos_a"].astype(int).tolist()
            pb_list = grp["pos_b"].astype(int).tolist()
            ma_list = grp["mut_a"].astype(str).tolist()
            mb_list = grp["mut_b"].astype(str).tolist()

            # Fast path when all mutations and pairs exist in the primary benchmark caches
            all_in_primary = (
                all((p, m) in mut_map for p, m in zip(pa_list, ma_list))
                and all((p, m) in mut_map for p, m in zip(pb_list, mb_list))
                and all((pa, pb) in pair_map for pa, pb in zip(pa_list, pb_list))
            )

            if all_in_primary:
                idx_a = np.fromiter(
                    (mut_map[(p, m)] for p, m in zip(pa_list, ma_list)), dtype=np.int64, count=len(idxs)
                )
                idx_b = np.fromiter(
                    (mut_map[(p, m)] for p, m in zip(pb_list, mb_list)), dtype=np.int64, count=len(idxs)
                )
                idx_pair = np.fromiter(
                    (pair_map[(pa, pb)] for pa, pb in zip(pa_list, pb_list)),
                    dtype=np.int64,
                    count=len(idxs),
                )
                delta_h_a[idxs] = dh_mat[idx_a]
                delta_h_b[idxs] = dh_mat[idx_b]
                geom[idxs] = geom_mat[idx_pair]
                llr_a[idxs] = np.fromiter(
                    (llr_map[(p, m)] for p, m in zip(pa_list, ma_list)),
                    dtype=np.float32,
                    count=len(idxs),
                )
                llr_b[idxs] = np.fromiter(
                    (llr_map[(p, m)] for p, m in zip(pb_list, mb_list)),
                    dtype=np.float32,
                    count=len(idxs),
                )
            else:
                vcache = self.get_virtual_2nd_shell(prot_str)
                v_dh_mat: np.ndarray = vcache["delta_h"].numpy()
                v_mut_map: Dict[Tuple[int, str], int] = vcache["mut_key_to_idx"]
                v_llr_map: Dict[Tuple[int, str], float] = vcache["masked_llr"]
                v_geom_mat: np.ndarray = vcache["geom_features"].numpy()
                v_pair_map: Dict[Tuple[int, int], int] = vcache["pair_to_idx"]

                for local_i, global_i in enumerate(idxs):
                    ka = (pa_list[local_i], ma_list[local_i])
                    kb = (pb_list[local_i], mb_list[local_i])
                    kp = (pa_list[local_i], pb_list[local_i])

                    if ka in mut_map:
                        delta_h_a[global_i] = dh_mat[mut_map[ka]]
                        llr_a[global_i] = float(llr_map[ka])
                    else:
                        delta_h_a[global_i] = v_dh_mat[v_mut_map[ka]]
                        llr_a[global_i] = float(v_llr_map[ka])

                    if kb in mut_map:
                        delta_h_b[global_i] = dh_mat[mut_map[kb]]
                        llr_b[global_i] = float(llr_map[kb])
                    else:
                        delta_h_b[global_i] = v_dh_mat[v_mut_map[kb]]
                        llr_b[global_i] = float(v_llr_map[kb])

                    if kp in pair_map:
                        geom[global_i] = geom_mat[pair_map[kp]]
                    else:
                        geom[global_i] = v_geom_mat[v_pair_map[kp]]

        aa_phys = compute_tabular_aa_features(df_reset)
        tabular = np.concatenate([aa_phys, geom], axis=1).astype(np.float32)

        bundle = FeatureBundle(
            delta_h_a=delta_h_a,
            delta_h_b=delta_h_b,
            geom=geom,
            tabular=tabular,
            zero_shot_llr_a=llr_a,
            zero_shot_llr_b=llr_b,
            zero_shot_llr_sum=(llr_a + llr_b).astype(np.float32),
        )
        bundle.verify_finite()
        return bundle
