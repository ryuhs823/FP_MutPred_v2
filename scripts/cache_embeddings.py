#!/usr/bin/env python3
"""Step 3 CLI: Extract and cache frozen ESM-2 embeddings and 3D pairwise geometry."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import RANDOM_SEED
from src.features import (
    ESM2_MODEL_NAME,
    GEOM_FEATURE_NAMES,
    PHYSICOCHEM_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    FeatureStore,
    extract_and_cache_esm2_for_protein,
    extract_and_cache_geometry_for_protein,
    load_esm2_model,
    select_device,
    set_all_seeds,
)

PROTEIN_TO_DATASETS = {
    "ctxm14": ["ctxm14_amp", "ctxm14_ctx"],
    "trpb": ["trpb"],
    "gb1": ["gb1"],
    "kras": ["kras_raf1"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen ESM-2 embeddings & 3D geometry (Step 3).")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Recompute existing caches.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_all_seeds(args.seed)

    total_t0 = time.perf_counter()
    device = torch.device("cpu") if args.cpu else select_device(prefer_mps=True)
    logging.info("Using device: %s | Model: %s", device, ESM2_MODEL_NAME)

    dfs = {
        name: pd.read_csv(args.processed_dir / f"{name}.csv")
        for name in ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
    }

    # Load ESM-2 once if any protein cache is missing or --force is set
    needs_esm = any(
        args.force or not (args.cache_dir / f"{prot}_esm2.pt").exists()
        for prot in PROTEIN_TO_DATASETS
    )
    tokenizer, model = None, None
    model_load_sec = 0.0
    if needs_esm:
        t_load = time.perf_counter()
        tokenizer, model, device = load_esm2_model(ESM2_MODEL_NAME, device=device)
        model_load_sec = time.perf_counter() - t_load
        logging.info("Loaded %s in %.2fs", ESM2_MODEL_NAME, model_load_sec)

    print("=" * 92)
    print(f"Step 3 Feature & Embedding Caching Summary (device={device}, model={ESM2_MODEL_NAME})")
    print("=" * 92)

    for prot, ds_names in PROTEIN_TO_DATASETS.items():
        prot_dfs = [dfs[n] for n in ds_names]

        t_g = time.perf_counter()
        geom_pt, geom_csv = extract_and_cache_geometry_for_protein(
            protein=prot,
            dfs=prot_dfs,
            raw_dir=args.raw_dir,
            cache_dir=args.cache_dir,
            force=args.force,
        )
        geom_sec = time.perf_counter() - t_g

        t_e = time.perf_counter()
        esm_pt = extract_and_cache_esm2_for_protein(
            protein=prot,
            dfs=prot_dfs,
            raw_dir=args.raw_dir,
            cache_dir=args.cache_dir,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=args.batch_size,
            force=args.force,
        )
        esm_sec = time.perf_counter() - t_e

        esm_data = torch.load(esm_pt, map_location="cpu", weights_only=False)
        geom_data = torch.load(geom_pt, map_location="cpu", weights_only=False)

        wt_shape = tuple(esm_data["wt_embeddings"].shape)
        dh_shape = tuple(esm_data["delta_h"].shape)
        geom_shape = tuple(geom_data["features"].shape)
        n_llr = len(esm_data["masked_llr"])
        nan_esm = int((~torch.isfinite(esm_data["delta_h"])).sum().item())
        nan_wt = int((~torch.isfinite(esm_data["wt_embeddings"])).sum().item())
        nan_geom = int((~torch.isfinite(geom_data["features"])).sum().item())

        print(
            f"[{prot:6s}] esm2_wt={wt_shape}, delta_h={dh_shape}, masked_llr={n_llr:4d} "
            f"(non-finite: {nan_wt + nan_esm}) | geom={geom_shape} (non-finite: {nan_geom}) | "
            f"esm_time={esm_sec:.2f}s, geom_time={geom_sec:.2f}s"
        )

    # Full end-to-end verification across every row of all 4 processed CSVs
    print("-" * 92)
    print("Dataset-level aligned FeatureBundle verification (zero NaNs/infs):")
    store = FeatureStore(args.cache_dir)
    for name in ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]:
        t_b = time.perf_counter()
        bundle = store.build_features(dfs[name])
        b_sec = time.perf_counter() - t_b
        bundle.verify_finite()
        print(
            f"  {name:10s}: delta_h_a={bundle.delta_h_a.shape}, delta_h_b={bundle.delta_h_b.shape}, "
            f"geom={bundle.geom.shape}, tabular={bundle.tabular.shape}, "
            f"llr_sum={bundle.zero_shot_llr_sum.shape} | load={b_sec:.2f}s | OK (0 NaN/Inf)"
        )

    print("-" * 92)
    print(f"3D Geometry features ({len(GEOM_FEATURE_NAMES)}): {GEOM_FEATURE_NAMES}")
    print(f"Physicochemical delta features ({len(PHYSICOCHEM_FEATURE_NAMES)}): {PHYSICOCHEM_FEATURE_NAMES}")
    print(f"Tabular features total ({len(TABULAR_FEATURE_NAMES)}): 80 one-hot AA + 6 physiochem + 12 geom")
    print(f"Model load time: {model_load_sec:.2f}s | Total runtime: {time.perf_counter() - total_t0:.2f}s")


if __name__ == "__main__":
    main()
