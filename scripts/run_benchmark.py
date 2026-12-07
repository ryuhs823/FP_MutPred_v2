#!/usr/bin/env python3
"""Step 5 CLI: Full benchmark across Additive, Zero-Shot ESM-2, LightGBM, and
PyTorch Pairwise Interaction Network (seq_only vs. seq_plus_3d) on all four splits
(random, held_out_pairs, held_out_rescue, lopo).

Saves:
  - Checkpoints to ``models/`` and demo checkpoints to ``results/checkpoints/``
  - Combined metrics to ``results/benchmark_summary.csv``
  - Unseen 1st-2nd ablation subset metrics to ``results/tables/ablation_1st2nd.csv``
  - Top-K (K=1..20) rescue hit-rate curves to ``results/tables/topk_curves.csv``
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import RANDOM_SEED
from src.features import FeatureStore, select_device, set_all_seeds
from src.metrics import evaluate_predictions, top_k_rescue_hit_rates
from src.models import (
    AdditiveBaseline,
    LightGBMEpistasisModel,
    ModelPredictions,
    PyTorchEpistasisModel,
    ZeroShotESM2Baseline,
)
from src.splits import (
    held_out_pairs_split,
    held_out_rescue_split,
    lopo_splits,
    random_split,
    zscore_by_dataset,
)

DATASET_NAMES = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
HELD_OUT_PAIRS_DATASETS = ["ctxm14_amp", "ctxm14_ctx", "gb1", "kras_raf1"]
TOPK_CURVE_KS = tuple(range(1, 21))


def _record_eval(
    records: List[Dict[str, object]],
    ablation_records: List[Dict[str, object]],
    topk_records: List[Dict[str, object]],
    dataset: str,
    split_name: str,
    model_name: str,
    test_df: pd.DataFrame,
    preds: ModelPredictions,
    fit_seconds: float = 0.0,
    best_epoch: int = 0,
) -> None:
    metrics = evaluate_predictions(
        test_df,
        y_ab_pred=preds.y_ab_pred,
        delta_epi_pred=preds.delta_epi_pred,
        rescue_scores=preds.rescue_scores,
        compute_rmse_y_ab=preds.calibrated_y_ab,
    )
    records.append(
        {
            "dataset": dataset,
            "split": split_name,
            "model": model_name,
            **metrics,
            "best_epoch": best_epoch,
            "fit_seconds": round(fit_seconds, 3),
        }
    )

    # Record unseen 1st-2nd shell-pair subset metrics for ablation analysis
    mask_12 = test_df["shell_pair"].to_numpy() == "1st-2nd"
    if mask_12.sum() >= 5:
        sub_df = test_df.loc[mask_12].reset_index(drop=True)
        m_12 = evaluate_predictions(
            sub_df,
            y_ab_pred=preds.y_ab_pred[mask_12],
            delta_epi_pred=preds.delta_epi_pred[mask_12],
            rescue_scores=preds.rescue_scores[mask_12],
            compute_rmse_y_ab=preds.calibrated_y_ab,
        )
        ablation_records.append(
            {
                "dataset": dataset,
                "split": split_name,
                "model": model_name,
                **m_12,
            }
        )

    # Record Top-K hit rate curve (K=1..20) on held_out_rescue and lopo
    if split_name in ("held_out_rescue", "lopo"):
        hits_all = top_k_rescue_hit_rates(test_df, preds.rescue_scores, ks=TOPK_CURVE_KS)
        for k, rate in hits_all.items():
            topk_records.append(
                {
                    "dataset": dataset,
                    "split": split_name,
                    "model": model_name,
                    "k": k,
                    "hit_rate": rate,
                }
            )


def run_full_benchmark(
    processed_dir: Path = Path("data/processed"),
    cache_dir: Path = Path("data/cache"),
    models_dir: Path = Path("models"),
    checkpoints_dir: Path = Path("results/checkpoints"),
    output_csv: Path = Path("results/benchmark_summary.csv"),
    tables_dir: Path = Path("results/tables"),
    max_epochs: int = 60,
    patience: int = 10,
    seed: int = RANDOM_SEED,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """Train & evaluate all baselines and PyTorch variants on all splits."""
    set_all_seeds(seed)
    dev = select_device(prefer_mps=True) if device is None else device
    logging.info("Running Step 5 full benchmark on device=%s (seed=%d)", dev, seed)

    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    store = FeatureStore(cache_dir)
    dfs = {name: pd.read_csv(processed_dir / f"{name}.csv") for name in DATASET_NAMES}
    bundles = {name: store.build_features(df) for name, df in dfs.items()}

    additive = AdditiveBaseline()
    zero_shot = ZeroShotESM2Baseline()

    records: List[Dict[str, object]] = []
    ablation_records: List[Dict[str, object]] = []
    topk_records: List[Dict[str, object]] = []

    # ------------------------------------------------------------------
    # 1-3. Single-dataset splits: random, held_out_pairs, held_out_rescue
    # ------------------------------------------------------------------
    for name in DATASET_NAMES:
        df = dfs[name]
        b = bundles[name]

        split_specs = [
            ("random", random_split(df, seed=seed)),
            ("held_out_rescue", held_out_rescue_split(df, seed=seed)),
        ]
        if name in HELD_OUT_PAIRS_DATASETS:
            split_specs.insert(1, ("held_out_pairs", held_out_pairs_split(df, seed=seed)))

        for split_name, sp in split_specs:
            train_df, val_df, test_df = sp.get_frames(df)
            test_bundle = store.build_features(test_df)

            y_tr = train_df["delta_epi"].to_numpy(dtype=np.float64)
            y_va = val_df["delta_epi"].to_numpy(dtype=np.float64)

            # Additive
            _record_eval(
                records, ablation_records, topk_records,
                name, split_name, additive.name, test_df, additive.predict(test_df),
            )

            # Zero-Shot ESM-2
            _record_eval(
                records, ablation_records, topk_records,
                name, split_name, zero_shot.name, test_df, zero_shot.predict(test_df, test_bundle),
            )

            # LightGBM
            t0 = time.perf_counter()
            lgb_m = LightGBMEpistasisModel(seed=seed)
            lgb_m.fit(
                b.tabular[sp.train_idx],
                y_tr,
                X_val=b.tabular[sp.val_idx],
                y_val=y_va,
            )
            lgb_sec = time.perf_counter() - t0
            lgb_preds = lgb_m.predict(test_df, test_bundle)
            _record_eval(
                records, ablation_records, topk_records,
                name, split_name, lgb_m.name, test_df, lgb_preds, fit_seconds=lgb_sec,
            )
            if split_name == "random":
                lgb_m.save(models_dir / f"{name}_random_lightgbm.joblib")
                lgb_m.save(checkpoints_dir / f"{name}_lightgbm.joblib")

            # PyTorch Pairwise Interaction Net: seq_only (ablation) & seq_plus_3d (primary)
            for use_3d in (False, True):
                t0 = time.perf_counter()
                pt_m = PyTorchEpistasisModel(
                    use_3d=use_3d,
                    max_epochs=max_epochs,
                    patience=patience,
                    seed=seed,
                    device=dev,
                )
                pt_m.fit(
                    b.delta_h_a[sp.train_idx],
                    b.delta_h_b[sp.train_idx],
                    b.geom[sp.train_idx],
                    y_tr,
                    b.delta_h_a[sp.val_idx],
                    b.delta_h_b[sp.val_idx],
                    b.geom[sp.val_idx],
                    y_va,
                )
                pt_sec = time.perf_counter() - t0
                pt_preds = pt_m.predict(test_df, test_bundle)
                _record_eval(
                    records, ablation_records, topk_records,
                    name, split_name, pt_m.name, test_df, pt_preds,
                    fit_seconds=pt_sec, best_epoch=pt_m.best_epoch,
                )

                ckpt_name = f"{name}_{split_name}_{pt_m.name}.pt"
                pt_m.save(models_dir / ckpt_name)
                if split_name == "random" and use_3d:
                    pt_m.save(checkpoints_dir / f"{name}_pytorch_seq_plus_3d.pt")

                logging.info(
                    "  %s / %s / %-20s | ep=%2d | rho_y=%.4f | rho_epi=%.4f | AUPRC=%.4f | Top5=%.3f (%.2fs)",
                    name,
                    split_name,
                    pt_m.name,
                    pt_m.best_epoch,
                    records[-1]["spearman_y_ab"],
                    records[-1]["spearman_delta_epi"],
                    records[-1]["auprc"],
                    records[-1]["top5_hit_rate"],
                    pt_sec,
                )

    # ------------------------------------------------------------------
    # 4. LOPO (Leave-One-Protein-Out Cross-Protein Transfer)
    # ------------------------------------------------------------------
    lopo_folds = lopo_splits(dfs, seed=seed)
    for target_name, (combined_df, sp) in lopo_folds.items():
        normed_df, z_stats = zscore_by_dataset(
            combined_df, columns=("delta_epi",), fit_indices=sp.train_idx
        )
        source_datasets = sp.metadata["source_datasets"]
        src_mean = float(np.mean([z_stats[ds]["delta_epi"][0] for ds in source_datasets]))
        src_std = float(np.mean([z_stats[ds]["delta_epi"][1] for ds in source_datasets]))

        comb_bundle = store.build_features(combined_df)
        test_df = combined_df.iloc[sp.test_idx].reset_index(drop=True)
        test_bundle = store.build_features(test_df)

        y_tr_z = normed_df["delta_epi_z"].to_numpy(dtype=np.float64)[sp.train_idx]
        y_va_z = normed_df["delta_epi_z"].to_numpy(dtype=np.float64)[sp.val_idx]

        # Additive
        _record_eval(
            records, ablation_records, topk_records,
            target_name, "lopo", additive.name, test_df, additive.predict(test_df),
        )

        # Zero-Shot ESM-2
        _record_eval(
            records, ablation_records, topk_records,
            target_name, "lopo", zero_shot.name, test_df, zero_shot.predict(test_df, test_bundle),
        )

        # LightGBM
        t0 = time.perf_counter()
        lgb_m = LightGBMEpistasisModel(seed=seed)
        lgb_m.fit(
            comb_bundle.tabular[sp.train_idx],
            y_tr_z,
            X_val=comb_bundle.tabular[sp.val_idx],
            y_val=y_va_z,
            target_unscale=(src_mean, src_std),
        )
        lgb_sec = time.perf_counter() - t0
        _record_eval(
            records, ablation_records, topk_records,
            target_name, "lopo", lgb_m.name, test_df, lgb_m.predict(test_df, test_bundle),
            fit_seconds=lgb_sec,
        )

        # PyTorch seq_only & seq_plus_3d on LOPO
        for use_3d in (False, True):
            t0 = time.perf_counter()
            pt_m = PyTorchEpistasisModel(
                use_3d=use_3d,
                max_epochs=max_epochs,
                patience=patience,
                seed=seed,
                device=dev,
            )
            pt_m.fit(
                comb_bundle.delta_h_a[sp.train_idx],
                comb_bundle.delta_h_b[sp.train_idx],
                comb_bundle.geom[sp.train_idx],
                y_tr_z,
                comb_bundle.delta_h_a[sp.val_idx],
                comb_bundle.delta_h_b[sp.val_idx],
                comb_bundle.geom[sp.val_idx],
                y_va_z,
                target_unscale=(src_mean, src_std),
            )
            pt_sec = time.perf_counter() - t0
            pt_preds = pt_m.predict(test_df, test_bundle)
            _record_eval(
                records, ablation_records, topk_records,
                target_name, "lopo", pt_m.name, test_df, pt_preds,
                fit_seconds=pt_sec, best_epoch=pt_m.best_epoch,
            )
            pt_m.save(models_dir / f"lopo_{target_name}_{pt_m.name}.pt")
            logging.info(
                "  LOPO target=%-10s / %-20s | ep=%2d | rho_y=%.4f | rho_epi=%.4f | AUPRC=%.4f | Top5=%.3f (%.2fs)",
                target_name,
                pt_m.name,
                pt_m.best_epoch,
                records[-1]["spearman_y_ab"],
                records[-1]["spearman_delta_epi"],
                records[-1]["auprc"],
                records[-1]["top5_hit_rate"],
                pt_sec,
            )

    summary_df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_csv, index=False)

    pd.DataFrame(ablation_records).to_csv(tables_dir / "ablation_1st2nd.csv", index=False)
    pd.DataFrame(topk_records).to_csv(tables_dir / "topk_curves.csv", index=False)
    logging.info("Saved combined benchmark summary (%d rows) -> %s", len(summary_df), output_csv)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Step 5 benchmark (baselines + PyTorch).")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("results/checkpoints"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/benchmark_summary.csv"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of MPS.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    t0 = time.perf_counter()
    dev = torch.device("cpu") if args.cpu else select_device(prefer_mps=True)
    df = run_full_benchmark(
        processed_dir=args.processed_dir,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        checkpoints_dir=args.checkpoints_dir,
        output_csv=args.output_csv,
        tables_dir=args.tables_dir,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
        device=dev,
    )
    print(f"\nCompleted full Step 5 benchmark on {dev} in {time.perf_counter() - t0:.2f}s.\n")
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
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
