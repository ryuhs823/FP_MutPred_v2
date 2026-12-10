#!/usr/bin/env python3
"""Pre-cache frozen ESM-2 embeddings & 3D geometry for ALL PDB 2nd-shell sites x 19 AAs.

Enables instant in-app Virtual Screening across every 2nd-shell residue in each crystal
structure (including untested 2nd-shell sites in CTX-M-14 and TrpB, plus full 19-AA /
cross-block coverage in GB1 and KRAS-RAF1) without touching the primary benchmark caches.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import RANDOM_SEED
from src.features import (
    ESM2_MODEL_NAME,
    extract_and_cache_virtual_2nd_shell_for_protein,
    load_esm2_model,
    select_device,
    set_all_seeds,
)

PROTEINS = ["ctxm14", "trpb", "gb1", "kras"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache frozen ESM-2 & 3D geometry for all PDB 2nd-shell sites x 19 AAs."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true", help="Recompute existing virtual caches.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    set_all_seeds(args.seed)

    device = torch.device("cpu") if args.cpu else select_device(prefer_mps=True)
    t0 = time.perf_counter()

    needs_esm = any(
        args.force or not (args.cache_dir / f"{prot}_virtual_2nd_shell.pt").exists()
        for prot in ["ctxm14", "trpb"]
    )
    tokenizer, model = None, None
    if needs_esm:
        tokenizer, model, device = load_esm2_model(ESM2_MODEL_NAME, device=device)

    for prot in PROTEINS:
        pt_path = extract_and_cache_virtual_2nd_shell_for_protein(
            protein=prot,
            raw_dir=args.raw_dir,
            cache_dir=args.cache_dir,
            tokenizer=tokenizer,
            model=model,
            device=device,
            batch_size=args.batch_size,
            force=args.force,
        )
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        print(
            f"{prot:8s} | 1st sites={len(payload['first_shell_positions']):2d} | "
            f"2nd sites={len(payload['second_shell_positions']):2d} | "
            f"2nd muts={len(payload['mut_keys']):3d} "
            f"(reused={payload['n_reused_muts']:3d}, new={payload['n_computed_muts']:3d}) | "
            f"1st-2nd pairs={len(payload['pair_keys']):4d}"
        )

    print(f"Done in {time.perf_counter() - t0:.2f}s (device={device}).")


if __name__ == "__main__":
    main()
