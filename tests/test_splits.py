"""Unit and zero-leakage tests for src/splits.py on synthetic and real datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_utils import PROCESSED_COLUMNS, TAU_DEL, TAU_RESCUE, orient_and_standardize
from src.splits import (
    DATASET_TO_PROTEIN,
    canonical_position_pairs,
    held_out_pairs_split,
    held_out_rescue_split,
    lopo_splits,
    random_split,
    verify_disjoint_indices,
    verify_held_out_pairs_no_leakage,
    verify_held_out_rescue_no_leakage,
    verify_lopo_no_leakage,
    zscore_by_dataset,
)

PROCESSED_DIR = Path("data/processed")


def _make_synthetic_dataset(dataset_name: str, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic double-mutant DataFrame for fast unit testing."""
    rng = np.random.default_rng(seed)
    positions_1st = [10, 11, 12, 13]
    positions_2nd = [20, 21, 22, 23]
    positions_dist = [30, 31]
    shells = {p: "1st" for p in positions_1st}
    shells.update({p: "2nd" for p in positions_2nd})
    shells.update({p: "distal" for p in positions_dist})

    all_pos = positions_1st + positions_2nd + positions_dist
    muts = ["A", "C", "D", "E", "F", "G"]
    rows = []
    for i in range(len(all_pos)):
        for j in range(i + 1, len(all_pos)):
            p1, p2 = all_pos[i], all_pos[j]
            for m1 in muts:
                y1 = -0.8 if (shells[p1] == "1st" and m1 in ("A", "C", "D", "E")) else -0.1
                for m2 in muts:
                    y2 = -0.7 if (shells[p2] == "1st" and m2 in ("A", "C")) else -0.05
                    # Inject genuine compensatory rescues for specific 1st-shell mutants
                    if shells[p1] == "1st" and y1 < TAU_DEL and m1 in ("A", "C", "D") and m2 == "G":
                        yab = -0.05
                    else:
                        yab = y1 + y2 + float(rng.normal(0.0, 0.1))
                    rows.append((p1, p2, "V", "L", m1, m2, shells[p1], shells[p2], 0.0, y1, y2, yab))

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
    return orient_and_standardize(df, dataset_name=dataset_name)


def test_random_split_disjoint_and_deterministic() -> None:
    df = _make_synthetic_dataset("ctxm14_amp", seed=1)
    s1 = random_split(df, seed=42)
    s2 = random_split(df, seed=42)
    verify_disjoint_indices(s1, n_rows=len(df), require_complete=True)
    assert np.array_equal(s1.train_idx, s2.train_idx)
    assert np.array_equal(s1.val_idx, s2.val_idx)
    assert np.array_equal(s1.test_idx, s2.test_idx)
    # Stratified rescues appear in train, val, and test
    assert df.iloc[s1.train_idx]["is_rescue"].sum() > 0
    assert df.iloc[s1.val_idx]["is_rescue"].sum() > 0
    assert df.iloc[s1.test_idx]["is_rescue"].sum() > 0


def test_held_out_pairs_zero_leakage_synthetic() -> None:
    df = _make_synthetic_dataset("ctxm14_amp", seed=2)
    split = held_out_pairs_split(df, seed=42)
    verify_held_out_pairs_no_leakage(df, split)

    test_df = df.iloc[split.test_idx]
    assert (test_df["shell_pair"] == "1st-2nd").any(), "1st-2nd shell pairs must appear in test"

    pairs = canonical_position_pairs(df)
    tr_p = {pairs[i] for i in split.train_idx}
    va_p = {pairs[i] for i in split.val_idx}
    te_p = {pairs[i] for i in split.test_idx}
    assert tr_p.isdisjoint(te_p)
    assert tr_p.isdisjoint(va_p)
    assert va_p.isdisjoint(te_p)


def test_held_out_rescue_zero_leakage_both_slots_synthetic() -> None:
    df = _make_synthetic_dataset("ctxm14_amp", seed=3)
    split = held_out_rescue_split(df, seed=42)
    verify_held_out_rescue_no_leakage(df, split)

    m_test = set(split.metadata["test_mutations"])
    m_val = set(split.metadata["val_mutations"])
    assert len(m_test) > 0 and len(m_val) > 0

    train_df = df.iloc[split.train_idx]
    val_df = df.iloc[split.val_idx]
    test_df = df.iloc[split.test_idx]

    # Neither pos_a/mut_a nor pos_b/mut_b in train may contain any held-out mutation
    train_muts = set(zip(train_df["pos_a"], train_df["mut_a"])) | set(
        zip(train_df["pos_b"], train_df["mut_b"])
    )
    assert train_muts.isdisjoint(m_test)
    assert train_muts.isdisjoint(m_val)

    # Val may not contain test mutations in either slot
    val_muts = set(zip(val_df["pos_a"], val_df["mut_a"])) | set(
        zip(val_df["pos_b"], val_df["mut_b"])
    )
    assert val_muts.isdisjoint(m_test)

    # Test must contain rescues (including 1st-2nd)
    assert test_df["is_rescue"].sum() > 0
    assert ((test_df["is_rescue"] == 1) & (test_df["shell_pair"] == "1st-2nd")).sum() > 0


def test_lopo_zero_protein_leakage_and_zscore() -> None:
    datasets = {
        "ctxm14_amp": _make_synthetic_dataset("ctxm14_amp", seed=10),
        "ctxm14_ctx": _make_synthetic_dataset("ctxm14_ctx", seed=11),
        "trpb": _make_synthetic_dataset("trpb", seed=12),
        "gb1": _make_synthetic_dataset("gb1", seed=13),
    }
    folds = lopo_splits(datasets, seed=42)
    assert set(folds.keys()) == {"ctxm14_amp", "ctxm14_ctx", "trpb", "gb1"}

    for target_name, (combined, split) in folds.items():
        verify_lopo_no_leakage(combined, split)
        target_protein = DATASET_TO_PROTEIN[target_name]
        tr_ds = set(combined.iloc[split.train_idx]["dataset"].unique())
        va_ds = set(combined.iloc[split.val_idx]["dataset"].unique())
        te_ds = set(combined.iloc[split.test_idx]["dataset"].unique())
        assert te_ds == {target_name}
        # Crucial: holding out ctxm14_amp must ALSO exclude ctxm14_ctx from train/val!
        for ds in tr_ds | va_ds:
            assert DATASET_TO_PROTEIN[ds] != target_protein

        normed, stats = zscore_by_dataset(combined, fit_indices=split.train_idx)
        assert "delta_epi_z" in normed.columns
        for src_ds in tr_ds:
            sub = normed.iloc[split.train_idx]
            sub = sub[sub["dataset"] == src_ds]
            assert abs(float(sub["delta_epi_z"].mean())) < 1e-6
            assert abs(float(sub["delta_epi_z"].std(ddof=0)) - 1.0) < 1e-6


@pytest.mark.parametrize("name", ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"])
def test_real_processed_splits_zero_leakage(name: str) -> None:
    csv_path = PROCESSED_DIR / f"{name}.csv"
    if not csv_path.exists():
        pytest.skip(f"{csv_path} not generated yet")

    df = pd.read_csv(csv_path)
    assert list(df.columns) == PROCESSED_COLUMNS

    # 1. random
    s_rand = random_split(df, seed=42)
    verify_disjoint_indices(s_rand, n_rows=len(df), require_complete=True)
    assert df.iloc[s_rand.test_idx]["is_rescue"].sum() > 0

    # 2. held_out_pairs (CTX-M-14, GB1, KRAS-RAF1)
    if name in ("ctxm14_amp", "ctxm14_ctx", "gb1", "kras_raf1"):
        s_pairs = held_out_pairs_split(df, seed=42)
        verify_held_out_pairs_no_leakage(df, s_pairs)
        assert (df.iloc[s_pairs.test_idx]["shell_pair"] == "1st-2nd").any()
        assert df.iloc[s_pairs.test_idx]["is_rescue"].sum() > 0

    # 3. held_out_rescue
    s_res = held_out_rescue_split(df, seed=42)
    verify_held_out_rescue_no_leakage(df, s_res)
    test_df = df.iloc[s_res.test_idx]
    assert test_df["is_rescue"].sum() > 0
    assert ((test_df["is_rescue"] == 1) & (test_df["shell_pair"] == "1st-2nd")).sum() > 0


def test_real_lopo_zero_leakage() -> None:
    names = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
    if not all((PROCESSED_DIR / f"{n}.csv").exists() for n in names):
        pytest.skip("Processed CSVs not all generated yet")

    datasets = {n: pd.read_csv(PROCESSED_DIR / f"{n}.csv") for n in names}
    folds = lopo_splits(datasets, seed=42)
    for target_name, (combined, split) in folds.items():
        verify_lopo_no_leakage(combined, split)
        assert len(split.test_idx) == len(datasets[target_name])
