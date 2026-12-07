"""Zero-leakage dataset splitters for first-to-second shell epistasis benchmarks.

Implements four deterministic split strategies (seed=42):
  1. random          : Stratified 80/10/10 train/val/test baseline split.
  2. held_out_pairs  : 70/15/15 split over canonical unordered position pairs
                       (min(pos_a, pos_b), max(pos_a, pos_b)), stratified by shell_pair.
  3. held_out_rescue : Holds out deleterious 1st-shell single mutations (pos_a, mut_a)
                       completely from double-mutant training (zero occurrences in either
                       slot a or slot b of train; zero test mutations in val).
  4. lopo            : Leave-One-Protein-Out cross-protein transfer across the three
                       protein families (ctxm14, trpb, gb1), with per-dataset z-scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.data_utils import RANDOM_SEED, TAU_DEL

# Protein-family mapping so ctxm14_amp and ctxm14_ctx are ALWAYS held out together in LOPO.
DATASET_TO_PROTEIN: Dict[str, str] = {
    "ctxm14_amp": "ctxm14",
    "ctxm14_ctx": "ctxm14",
    "trpb": "trpb",
    "gb1": "gb1",
    "kras_raf1": "kras",
}


@dataclass(frozen=True)
class SplitResult:
    """Container for deterministic train/val/test positional index splits."""

    split_name: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_frames(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Slice ``df`` into (train_df, val_df, test_df) using positional indices."""
        return (
            df.iloc[self.train_idx].reset_index(drop=True),
            df.iloc[self.val_idx].reset_index(drop=True),
            df.iloc[self.test_idx].reset_index(drop=True),
        )


def canonical_position_pairs(df: pd.DataFrame) -> List[Tuple[int, int]]:
    """Return canonical unordered position pairs (min(pos_a, pos_b), max(pos_a, pos_b))."""
    pa = df["pos_a"].to_numpy(dtype=int)
    pb = df["pos_b"].to_numpy(dtype=int)
    lo = np.minimum(pa, pb)
    hi = np.maximum(pa, pb)
    return list(zip(lo.tolist(), hi.tolist()))


def _allocate_group_counts(n: int, train_frac: float, val_frac: float) -> Tuple[int, int, int]:
    """Deterministically allocate ``n`` items into (n_train, n_val, n_test).

    When ``n >= 3``, guarantees at least 1 item in each of train, val, and test so
    rare strata (e.g., 1st-2nd rescued mutations in TrpB) are always represented.
    """
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1

    test_frac = 1.0 - train_frac - val_frac
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def _stratified_item_split(
    items_by_stratum: Mapping[Any, Sequence[Any]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Split arbitrary unique items into train/val/test stratified by key."""
    rng = np.random.default_rng(seed)
    train_items: List[Any] = []
    val_items: List[Any] = []
    test_items: List[Any] = []

    for stratum in sorted(items_by_stratum.keys(), key=lambda x: str(x)):
        items = list(items_by_stratum[stratum])
        if not items:
            continue
        order = rng.permutation(len(items))
        shuffled = [items[i] for i in order]
        n_tr, n_va, n_te = _allocate_group_counts(len(shuffled), train_frac, val_frac)
        train_items.extend(shuffled[:n_tr])
        val_items.extend(shuffled[n_tr : n_tr + n_va])
        test_items.extend(shuffled[n_tr + n_va : n_tr + n_va + n_te])

    return train_items, val_items, test_items


def random_split(
    df: pd.DataFrame,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    seed: int = RANDOM_SEED,
) -> SplitResult:
    """Stratified 80/10/10 train/val/test random split (stratified on is_rescue)."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) with sum < 1.")

    strata: Dict[int, List[int]] = {}
    if "is_rescue" in df.columns:
        for label in sorted(df["is_rescue"].unique().tolist()):
            strata[int(label)] = np.flatnonzero(df["is_rescue"].to_numpy() == label).tolist()
    else:
        strata[0] = list(range(len(df)))

    tr, va, te = _stratified_item_split(strata, train_frac=train_frac, val_frac=val_frac, seed=seed)
    res = SplitResult(
        split_name="random",
        train_idx=np.sort(np.asarray(tr, dtype=int)),
        val_idx=np.sort(np.asarray(va, dtype=int)),
        test_idx=np.sort(np.asarray(te, dtype=int)),
        metadata={"seed": seed, "train_frac": train_frac, "val_frac": val_frac},
    )
    verify_disjoint_indices(res, n_rows=len(df), require_complete=True)
    return res


def held_out_pairs_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = RANDOM_SEED,
) -> SplitResult:
    """Split by unseen canonical residue position pairs, stratified by shell_pair.

    Guarantees zero overlap of unordered position pairs (min(pos_a, pos_b), max(pos_a, pos_b))
    across train, val, and test, and represents 1st-2nd shell pairs in test whenever present.
    """
    pairs = canonical_position_pairs(df)
    pair_to_shell: Dict[Tuple[int, int], str] = {}
    pair_has_rescue: Dict[Tuple[int, int], int] = {}
    is_res_col = df["is_rescue"].astype(int).tolist() if "is_rescue" in df.columns else [0] * len(df)
    for pair, sp, res_flag in zip(pairs, df["shell_pair"].astype(str).tolist(), is_res_col):
        if pair in pair_to_shell and pair_to_shell[pair] != sp:
            raise ValueError(f"Inconsistent shell_pair for {pair}: {pair_to_shell[pair]} vs {sp}")
        pair_to_shell[pair] = sp
        pair_has_rescue[pair] = max(pair_has_rescue.get(pair, 0), res_flag)

    if len(pair_to_shell) < 3:
        raise ValueError(
            f"held_out_pairs requires at least 3 unique position pairs, found {len(pair_to_shell)}"
        )

    strata: Dict[Tuple[str, int], List[Tuple[int, int]]] = {}
    for pair in sorted(pair_to_shell.keys()):
        strata.setdefault((pair_to_shell[pair], pair_has_rescue[pair]), []).append(pair)

    tr_pairs, va_pairs, te_pairs = _stratified_item_split(
        strata, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    tr_set, va_set, te_set = set(tr_pairs), set(va_pairs), set(te_pairs)

    train_idx = np.asarray([i for i, p in enumerate(pairs) if p in tr_set], dtype=int)
    val_idx = np.asarray([i for i, p in enumerate(pairs) if p in va_set], dtype=int)
    test_idx = np.asarray([i for i, p in enumerate(pairs) if p in te_set], dtype=int)

    res = SplitResult(
        split_name="held_out_pairs",
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        metadata={
            "seed": seed,
            "train_pairs": sorted(tr_set),
            "val_pairs": sorted(va_set),
            "test_pairs": sorted(te_set),
        },
    )
    verify_held_out_pairs_no_leakage(df, res)
    return res


def held_out_rescue_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    tau_del: float = TAU_DEL,
    seed: int = RANDOM_SEED,
) -> SplitResult:
    """Hold out deleterious 1st-shell single mutations (pos_a, mut_a) completely from training.

    Partitions all unique deleterious 1st-shell mutations (shell_a == '1st' & y_a < tau_del)
    into M_train, M_val, and M_test, stratified by rescue tier:
      - tier 2: has >= 1 rescue in a 1st-2nd shell pair
      - tier 1: has >= 1 rescue (non 1st-2nd, e.g. 1st-1st or 1st-distal)
      - tier 0: deleterious 1st-shell mutation with 0 rescues

    Zero-leakage row assignment:
      - test  : all rows where (pos_a, mut_a) in M_test (full candidate pool per test query)
      - val   : all rows where (pos_a, mut_a) in M_val AND (pos_b, mut_b) not in M_test
      - train : all remaining rows where NEITHER (pos_a, mut_a) NOR (pos_b, mut_b) is in
                (M_val | M_test)
    """
    del_mask = (df["shell_a"] == "1st") & (df["y_a"] < tau_del)
    del_df = df.loc[del_mask]
    if del_df.empty:
        raise ValueError("No deleterious 1st-shell mutations found for held_out_rescue split.")

    # Classify each deleterious 1st-shell mutation into a rescue tier for stratification
    mut_tiers: Dict[int, List[Tuple[int, str]]] = {0: [], 1: [], 2: []}
    grouped = del_df.groupby(["pos_a", "mut_a"], sort=True)
    for (pos_a, mut_a), grp in grouped:
        has_12 = bool(((grp["is_rescue"] == 1) & (grp["shell_pair"] == "1st-2nd")).any())
        has_any = bool((grp["is_rescue"] == 1).any())
        tier = 2 if has_12 else (1 if has_any else 0)
        mut_tiers[tier].append((int(pos_a), str(mut_a)))

    tr_muts, va_muts, te_muts = _stratified_item_split(
        mut_tiers, train_frac=train_frac, val_frac=val_frac, seed=seed
    )
    m_val: Set[Tuple[int, str]] = set(va_muts)
    m_test: Set[Tuple[int, str]] = set(te_muts)
    m_held = m_val | m_test

    mut_a_col = list(zip(df["pos_a"].astype(int).tolist(), df["mut_a"].astype(str).tolist()))
    mut_b_col = list(zip(df["pos_b"].astype(int).tolist(), df["mut_b"].astype(str).tolist()))

    in_test_a = np.fromiter((m in m_test for m in mut_a_col), dtype=bool, count=len(df))
    in_val_a = np.fromiter((m in m_val for m in mut_a_col), dtype=bool, count=len(df))
    in_test_b = np.fromiter((m in m_test for m in mut_b_col), dtype=bool, count=len(df))
    in_held_b = np.fromiter((m in m_held for m in mut_b_col), dtype=bool, count=len(df))

    test_mask = in_test_a
    val_mask = in_val_a & (~in_test_b)
    train_mask = (~in_test_a) & (~in_val_a) & (~in_held_b)
    excluded_cross_count = int((~(test_mask | val_mask | train_mask)).sum())

    res = SplitResult(
        split_name="held_out_rescue",
        train_idx=np.flatnonzero(train_mask),
        val_idx=np.flatnonzero(val_mask),
        test_idx=np.flatnonzero(test_mask),
        metadata={
            "seed": seed,
            "tau_del": tau_del,
            "train_del_mutations": sorted(tr_muts),
            "val_mutations": sorted(m_val),
            "test_mutations": sorted(m_test),
            "excluded_cross_slot_rows": excluded_cross_count,
        },
    )
    verify_held_out_rescue_no_leakage(df, res)
    return res


def lopo_splits(
    datasets: Mapping[str, pd.DataFrame],
    val_frac: float = 0.10,
    seed: int = RANDOM_SEED,
    protein_map: Mapping[str, str] = DATASET_TO_PROTEIN,
) -> Dict[str, Tuple[pd.DataFrame, SplitResult]]:
    """Build Leave-One-Protein-Out (LOPO) cross-protein transfer splits.

    Returns a dictionary keyed by target dataset name (``ctxm14_amp``, ``ctxm14_ctx``,
    ``trpb``, ``gb1``) mapping to ``(combined_df, SplitResult)``.

    Crucially, datasets sharing the same protein family (e.g., ``ctxm14_amp`` and
    ``ctxm14_ctx``) are NEVER split between train and test: when evaluating on either
    CTX-M-14 substrate, BOTH CTX-M-14 datasets are excluded from training/validation.
    """
    all_names = list(datasets.keys())
    for name in all_names:
        if name not in protein_map:
            raise KeyError(f"Dataset {name!r} missing from protein_map")

    results: Dict[str, Tuple[pd.DataFrame, SplitResult]] = {}

    for target_name in all_names:
        target_protein = protein_map[target_name]
        source_names = [n for n in all_names if protein_map[n] != target_protein]
        if not source_names:
            raise ValueError(f"No source proteins available when holding out {target_protein!r}")

        source_frames = [datasets[n].copy() for n in source_names]
        source_df = pd.concat(source_frames, axis=0, ignore_index=True)
        target_df = datasets[target_name].copy().reset_index(drop=True)

        # Stratified train/val split within source proteins by (dataset, is_rescue)
        strata: Dict[Tuple[str, int], List[int]] = {}
        for idx, (ds, res_flag) in enumerate(
            zip(source_df["dataset"].astype(str), source_df["is_rescue"].astype(int))
        ):
            strata.setdefault((ds, res_flag), []).append(idx)

        rng = np.random.default_rng(seed)
        train_idx_list: List[int] = []
        val_idx_list: List[int] = []
        for key in sorted(strata.keys()):
            idxs = strata[key]
            perm = rng.permutation(len(idxs))
            shuffled = [idxs[i] for i in perm]
            n_val = max(1, int(round(len(shuffled) * val_frac))) if len(shuffled) >= 2 else 0
            val_idx_list.extend(shuffled[:n_val])
            train_idx_list.extend(shuffled[n_val:])

        combined_df = pd.concat([source_df, target_df], axis=0, ignore_index=True)
        offset = len(source_df)

        split_res = SplitResult(
            split_name=f"lopo_{target_name}",
            train_idx=np.sort(np.asarray(train_idx_list, dtype=int)),
            val_idx=np.sort(np.asarray(val_idx_list, dtype=int)),
            test_idx=np.arange(offset, offset + len(target_df), dtype=int),
            metadata={
                "seed": seed,
                "target_dataset": target_name,
                "target_protein": target_protein,
                "source_datasets": source_names,
                "source_proteins": sorted({protein_map[n] for n in source_names}),
            },
        )
        verify_lopo_no_leakage(combined_df, split_res, protein_map=protein_map)
        results[target_name] = (combined_df, split_res)

    return results


def zscore_by_dataset(
    df: pd.DataFrame,
    columns: Sequence[str] = ("y_a", "y_b", "y_ab", "delta_epi"),
    fit_indices: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Per-dataset z-score normalization for multi-protein LOPO training.

    For each dataset present in ``fit_indices`` (or all rows of that dataset if it is
    an unseen zero-shot target protein), computes (mean, std) and stores ``<col>_z``.
    """
    out = df.copy()
    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    fit_set = set(fit_indices.tolist()) if fit_indices is not None else None

    for ds, grp in out.groupby("dataset", sort=True):
        if fit_set is not None:
            fit_grp = grp.loc[[i for i in grp.index if i in fit_set]]
            ref = fit_grp if len(fit_grp) > 0 else grp
        else:
            ref = grp

        stats[str(ds)] = {}
        for col in columns:
            mean = float(ref[col].mean())
            std = float(ref[col].std(ddof=0))
            if std < 1e-8:
                std = 1.0
            stats[str(ds)][col] = (mean, std)
            out.loc[grp.index, f"{col}_z"] = (out.loc[grp.index, col] - mean) / std

    return out, stats


# ---------------------------------------------------------------------------
# Strict zero-leakage verification assertions
# ---------------------------------------------------------------------------


def verify_disjoint_indices(
    split: SplitResult,
    n_rows: int,
    require_complete: bool = False,
) -> None:
    """Assert train, val, and test indices are valid, sorted, and pairwise disjoint."""
    tr = set(split.train_idx.tolist())
    va = set(split.val_idx.tolist())
    te = set(split.test_idx.tolist())

    assert len(tr & va) == 0, f"{split.split_name}: train/val index overlap"
    assert len(tr & te) == 0, f"{split.split_name}: train/test index overlap"
    assert len(va & te) == 0, f"{split.split_name}: val/test index overlap"

    all_idx = tr | va | te
    assert all(0 <= i < n_rows for i in all_idx), f"{split.split_name}: out-of-bounds index"
    if require_complete:
        assert len(all_idx) == n_rows, (
            f"{split.split_name}: expected {n_rows} total indices, got {len(all_idx)}"
        )


def verify_held_out_pairs_no_leakage(df: pd.DataFrame, split: SplitResult) -> None:
    """Assert zero overlap of canonical position pairs across train, val, and test."""
    verify_disjoint_indices(split, n_rows=len(df), require_complete=True)
    pairs = canonical_position_pairs(df)
    tr_p = {pairs[i] for i in split.train_idx}
    va_p = {pairs[i] for i in split.val_idx}
    te_p = {pairs[i] for i in split.test_idx}

    assert len(tr_p & te_p) == 0, f"Leakage: train/test share position pairs {tr_p & te_p}"
    assert len(tr_p & va_p) == 0, f"Leakage: train/val share position pairs {tr_p & va_p}"
    assert len(va_p & te_p) == 0, f"Leakage: val/test share position pairs {va_p & te_p}"


def verify_held_out_rescue_no_leakage(df: pd.DataFrame, split: SplitResult) -> None:
    """Assert held-out 1st-shell mutations never appear in training (slot a OR slot b)."""
    verify_disjoint_indices(split, n_rows=len(df), require_complete=False)
    m_val = set(split.metadata["val_mutations"])
    m_test = set(split.metadata["test_mutations"])
    assert len(m_val & m_test) == 0, "Leakage: val_mutations and test_mutations overlap"

    train_df = df.iloc[split.train_idx]
    val_df = df.iloc[split.val_idx]

    train_muts_a = set(zip(train_df["pos_a"].astype(int), train_df["mut_a"].astype(str)))
    train_muts_b = set(zip(train_df["pos_b"].astype(int), train_df["mut_b"].astype(str)))
    train_all = train_muts_a | train_muts_b

    assert len(train_all & m_test) == 0, f"Leakage: test mutations found in train: {train_all & m_test}"
    assert len(train_all & m_val) == 0, f"Leakage: val mutations found in train: {train_all & m_val}"

    val_muts_a = set(zip(val_df["pos_a"].astype(int), val_df["mut_a"].astype(str)))
    val_muts_b = set(zip(val_df["pos_b"].astype(int), val_df["mut_b"].astype(str)))
    assert len((val_muts_a | val_muts_b) & m_test) == 0, "Leakage: test mutations found in val"


def verify_lopo_no_leakage(
    combined_df: pd.DataFrame,
    split: SplitResult,
    protein_map: Mapping[str, str] = DATASET_TO_PROTEIN,
) -> None:
    """Assert zero protein-family overlap between train/val and test in LOPO."""
    verify_disjoint_indices(split, n_rows=len(combined_df), require_complete=True)
    tr_prots = {protein_map[d] for d in combined_df.iloc[split.train_idx]["dataset"].unique()}
    va_prots = {protein_map[d] for d in combined_df.iloc[split.val_idx]["dataset"].unique()}
    te_prots = {protein_map[d] for d in combined_df.iloc[split.test_idx]["dataset"].unique()}

    assert len(te_prots) == 1, f"LOPO test must contain exactly 1 target protein, got {te_prots}"
    assert len(tr_prots & te_prots) == 0, f"LOPO leakage: train/test share protein {tr_prots & te_prots}"
    assert len(va_prots & te_prots) == 0, f"LOPO leakage: val/test share protein {va_prots & te_prots}"
