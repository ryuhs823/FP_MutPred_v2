#!/usr/bin/env python3
"""Step 4 CLI: Run Additive, Zero-Shot ESM-2, and LightGBM baselines across all splits."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import RANDOM_SEED
from src.features import FeatureStore, set_all_seeds
from src.metrics import evaluate_predictions
from src.models import AdditiveBaseline, LightGBMEpistasisModel, ZeroShotESM2Baseline
from src.splits import (
    held_out_pairs_split,
    held_out_rescue_split,
    lopo_splits,
    random_split,
    zscore_by_dataset,
)

DATASET_NAMES = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1"]
HELD_OUT_PAIRS_DATASETS = ["ctxm14_amp", "ctxm14_ctx", "gb1"]


def _eval_and_record(
    records: List[Dict[str, object]],
    dataset: str,
    split_name: str,
    model_name: str,
    test_df: pd.DataFrame,
    preds,
    fit_seconds: float = 0.0,
) -> None:
    metrics = evaluate_predictions(
        test_df,
        y_ab_pred=preds.y_ab_pred,
        delta_epi_pred=preds.delta_epi_pred,
        rescue_scores=preds.rescue_scores,
        compute_rmse_y_ab=preds.calibrated_y_ab,
    )
    row: Dict[str, object] = {
        "dataset": dataset,
        "split": split_name,
        "model": model_name,
        **metrics,
        "fit_seconds": round(fit_seconds, 3),
    }
    records.append(row)


def run_all_baselines(
    processed_dir: Path = Path("data/processed"),
    cache_dir: Path = Path("data/cache"),
    output_csv: Path = Path("results/baselines.csv"),
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Evaluate Additive, Zero-Shot ESM-2, and LightGBM across all four split types."""
    set_all_seeds(seed)
    store = FeatureStore(cache_dir)
    dfs = {name: pd.read_csv(processed_dir / f"{name}.csv") for name in DATASET_NAMES}
    bundles = {name: store.build_features(df) for name, df in dfs.items()}

    additive = AdditiveBaseline()
    zero_shot = ZeroShotESM2Baseline()
    records: List[Dict[str, object]] = []

    # 1-3. Single-dataset splits: random, held_out_pairs, held_out_rescue
    for name in DATASET_NAMES:
        df = dfs[name]
        full_bundle = bundles[name]

        split_specs = [
            ("random", random_split(df, seed=seed)),
            ("held_out_rescue", held_out_rescue_split(df, seed=seed)),
        ]
        if name in HELD_OUT_PAIRS_DATASETS:
            split_specs.insert(1, ("held_out_pairs", held_out_pairs_split(df, seed=seed)))

        for split_name, sp in split_specs:
            train_df, val_df, test_df = sp.get_frames(df)
            X_tr = full_bundle.tabular[sp.train_idx]
            X_va = full_bundle.tabular[sp.val_idx]
            X_te = full_bundle.tabular[sp.test_idx]
            y_tr = train_df["delta_epi"].to_numpy(dtype=np.float64)
            y_va = val_df["delta_epi"].to_numpy(dtype=np.float64)

            test_bundle = store.build_features(test_df)

            # Additive
            _eval_and_record(
                records, name, split_name, additive.name, test_df, additive.predict(test_df)
            )

            # Zero-Shot ESM-2
            _eval_and_record(
                records,
                name,
                split_name,
                zero_shot.name,
                test_df,
                zero_shot.predict(test_df, test_bundle),
            )

            # LightGBM
            t0 = time.perf_counter()
            lgb_model = LightGBMEpistasisModel(seed=seed)
            lgb_model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
            fit_sec = time.perf_counter() - t0
            _eval_and_record(
                records,
                name,
                split_name,
                lgb_model.name,
                test_df,
                lgb_model.predict(test_df, test_bundle),
                fit_seconds=fit_sec,
            )

            logging.info("Finished %s / %s (LightGBM fit %.2fs)", name, split_name, fit_sec)

    # 4. LOPO (Leave-One-Protein-Out cross-protein transfer)
    lopo_folds = lopo_splits(dfs, seed=seed)
    for target_name, (combined_df, sp) in lopo_folds.items():
        # Per-dataset z-scoring fit strictly on source training indices
        normed_df, z_stats = zscore_by_dataset(
            combined_df, columns=("delta_epi",), fit_indices=sp.train_idx
        )
        source_datasets = sp.metadata["source_datasets"]
        # Zero-leakage unscaling: average (mean, std) across source training datasets only
        src_mean = float(np.mean([z_stats[ds]["delta_epi"][0] for ds in source_datasets]))
        src_std = float(np.mean([z_stats[ds]["delta_epi"][1] for ds in source_datasets]))

        comb_bundle = store.build_features(combined_df)
        test_df = combined_df.iloc[sp.test_idx].reset_index(drop=True)
        test_bundle = store.build_features(test_df)

        # Additive
        _eval_and_record(
            records, target_name, "lopo", additive.name, test_df, additive.predict(test_df)
        )

        # Zero-Shot ESM-2
        _eval_and_record(
            records,
            target_name,
            "lopo",
            zero_shot.name,
            test_df,
            zero_shot.predict(test_df, test_bundle),
        )

        # LightGBM trained on z-scored delta_epi of source proteins
        t0 = time.perf_counter()
        lgb_model = LightGBMEpistasisModel(seed=seed)
        lgb_model.fit(
            comb_bundle.tabular[sp.train_idx],
            normed_df["delta_epi_z"].to_numpy(dtype=np.float64)[sp.train_idx],
            X_val=comb_bundle.tabular[sp.val_idx],
            y_val=normed_df["delta_epi_z"].to_numpy(dtype=np.float64)[sp.val_idx],
            target_unscale=(src_mean, src_std),
        )
        fit_sec = time.perf_counter() - t0
        _eval_and_record(
            records,
            target_name,
            "lopo",
            lgb_model.name,
            test_df,
            lgb_model.predict(test_df, test_bundle),
            fit_seconds=fit_sec,
        )
        logging.info("Finished LOPO target=%s (LightGBM fit %.2fs)", target_name, fit_sec)

    res_df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(output_csv, index=False)
    logging.info("Saved baseline results (%d rows) -> %s", len(res_df), output_csv)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 4 baseline benchmarks.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/baselines.csv"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    t0 = time.perf_counter()
    res_df = run_all_baselines(
        processed_dir=args.processed_dir,
        cache_dir=args.cache_dir,
        output_csv=args.output_csv,
        seed=args.seed,
    )
    print(f"\nCompleted all baselines in {time.perf_counter() - t0:.2f}s.\n")
    cols = [
        "dataset",
        "split",
        "model",
        "spearman_y_ab",
        "rmse_y_ab",
        "spearman_delta_epi",
        "rmse_delta_epi",
        "auroc",
        "auprc",
        "top5_hit_rate",
        "top10_hit_rate",
    ]
    print(res_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
