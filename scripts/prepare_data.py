#!/usr/bin/env python3
"""Step 1 CLI: Fetch raw files, annotate 3D shells, build standardized processed CSVs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (
    GB1_MAX_ROWS,
    PROCESSED_COLUMNS,
    RANDOM_SEED,
    TAU_DEL,
    TAU_RESCUE,
    prepare_all_datasets,
)


def print_dataset_report(csv_path: Path) -> None:
    """Print row counts, shell breakdowns, rescue counts, and 3 sample rows."""
    df = pd.read_csv(csv_path)
    assert list(df.columns) == PROCESSED_COLUMNS, f"Schema mismatch in {csv_path}"
    assert not df.isna().any().any(), f"NaN values detected in {csv_path}"

    n_rows = len(df)
    n_pairs = df.apply(lambda r: (min(r["pos_a"], r["pos_b"]), max(r["pos_a"], r["pos_b"])), axis=1).nunique()
    n_rescues = int(df["is_rescue"].sum())
    n_rescues_12 = int(((df["is_rescue"] == 1) & (df["shell_pair"] == "1st-2nd")).sum())
    n_uniq_del = df.loc[(df["shell_a"] == "1st") & (df["y_a"] < TAU_DEL), ["pos_a", "mut_a"]].drop_duplicates().shape[0]
    n_uniq_res = df.loc[df["is_rescue"] == 1, ["pos_a", "mut_a"]].drop_duplicates().shape[0]

    print("=" * 90)
    print(f"Dataset: {csv_path.name} ({csv_path})")
    print(f"  Total rows: {n_rows:,} | Unique position pairs: {n_pairs:,}")
    print(
        f"  Compensatory rescues (tau_del={TAU_DEL}, tau_rescue={TAU_RESCUE}, delta_epi>0): "
        f"{n_rescues:,} total ({n_rescues_12:,} in 1st-2nd) | "
        f"Rescued 1st-shell mutants: {n_uniq_res}/{n_uniq_del}"
    )
    print("  Shell-pair breakdown:")
    for sp, cnt in df["shell_pair"].value_counts().sort_index().items():
        res_sp = int(((df["shell_pair"] == sp) & (df["is_rescue"] == 1)).sum())
        print(f"    {sp:15s}: {cnt:7,d} rows ({100.0 * cnt / n_rows:5.1f}%) | rescues={res_sp:,d}")
    print("  3 sample rows:")
    print(df.head(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare standardized epistasis datasets (Step 1).")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--skip-download", action="store_true", help="Use existing files in raw-dir.")
    parser.add_argument("--force-download", action="store_true", help="Re-download all raw files.")
    parser.add_argument("--gb1-max-rows", type=int, default=GB1_MAX_ROWS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    outputs = prepare_all_datasets(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        skip_download=args.skip_download,
        force_download=args.force_download,
        gb1_max_rows=args.gb1_max_rows,
        seed=args.seed,
    )

    for name in ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]:
        print_dataset_report(outputs[name])


if __name__ == "__main__":
    main()
