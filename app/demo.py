"""Interactive Streamlit Demo (v2): First-to-Second Shell Compensatory Rescue Recommender.

Wired strictly to saved checkpoints in ``results/checkpoints/``, disk-cached
frozen ESM-2 + 3D PDB geometry features in ``data/cache/``, and benchmark
result tables in ``results/tables/``.

Launch locally with:
    .venv/bin/streamlit run app/demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as _lgb  # noqa: F401 - must be imported before torch on macOS (libomp)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import py3Dmol
import streamlit as st
import torch

torch.set_num_threads(1)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import (
    MODEL_LABELS,
    SPLIT_LABELS,
    build_ablation_bar_option,
    build_benchmark_bar_option,
    build_ctxm14_substrate_echarts,
    build_model_comparison_option,
    build_position_aa_profile_option,
    build_topk_curve_option,
)
from app.mol3d_viewer import (
    build_viewer_payload,
    load_pdb_structure_cache,
    render_persistent_mol3d_viewer,
    summarize_first_shell_sites,
    summarize_second_shell_sites,
)
from src.data_utils import (
    CTXM14_CATALYTIC_POSITIONS,
    TAU_DEL,
    get_protein_metadata,
)
from src.features import FeatureStore
from src.models import LightGBMEpistasisModel, PyTorchEpistasisModel
from src.splits import DATASET_TO_PROTEIN

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CHECKPOINTS_DIR = PROJECT_ROOT / "results" / "checkpoints"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

DATASET_DISPLAY: Dict[str, str] = {
    "ctxm14_amp": "CTX-M-14 β-Lactamase (Ampicillin)",
    "ctxm14_ctx": "CTX-M-14 β-Lactamase (Cefotaxime)",
    "trpb": "TrpB Active Site (Tm9D8*)",
    "gb1": "GB1 Binding Interface (IgG-Fc)",
    "kras_raf1": "KRAS–RAF1 Binding Interface (6VJJ)",
}

MODEL_DISPLAY: Dict[str, str] = {
    "pytorch_seq_plus_3d": "PyTorch Pairwise Interaction Net (ESM-2 + 3D Geometry)",
    "lightgbm": "LightGBM Tabular Baseline (AA + Physicochem + 3D)",
}

DEFAULT_MUTATION_PREFERENCE: Dict[str, Tuple[int, str]] = {
    "ctxm14_amp": (105, "W"),  # Y105W: showcases N106Y (Amp-only) vs N106Q (Ctx-only) rewiring
    "ctxm14_ctx": (105, "W"),
    "trpb": (228, "G"),        # S228G: rich 2nd-shell (F184) compensatory rescue spectrum
    "gb1": (39, "A"),          # Interface core 1st-shell mutant
    "kras_raf1": (37, "G"),    # E37G: dramatic 2nd-shell L56E / L53I compensatory rescues
}

CTXM14_LIGAND_VIEWER_CFG: Dict[str, Dict[str, object]] = {
    "ctxm14_amp": {
        "pdb_file": "7K2Y.pdb",
        "ligand_resn": "AIX",
        "ligand_label": "Ampicillin (AIX)",
        "ligand_color": "#FACC15",
        "label_fg": "#0e1117",
    },
    "ctxm14_ctx": {
        "pdb_file": "4PM5.pdb",
        "ligand_resn": "CE3",
        "ligand_label": "Cefotaxime (CE3)",
        "ligand_color": "#FACC15",
        "label_fg": "#0e1117",
    },
}


@st.cache_data(max_entries=16, show_spinner=False)
def load_dataset(dataset_key: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{dataset_key}.csv")


@st.cache_data(max_entries=8, show_spinner=False)
def load_benchmark_tables() -> Dict[str, pd.DataFrame]:
    """Load exported benchmark, ablation, LOPO, and Top-K curve tables."""
    return {
        "benchmark": pd.read_csv(TABLES_DIR / "benchmark_metrics.csv"),
        "ablation": pd.read_csv(TABLES_DIR / "ablation_metrics.csv"),
        "lopo": pd.read_csv(TABLES_DIR / "lopo_metrics.csv"),
        "topk": pd.read_csv(TABLES_DIR / "topk_curves.csv"),
    }


@st.cache_resource(show_spinner=False)
def load_feature_store() -> FeatureStore:
    return FeatureStore(CACHE_DIR)


@st.cache_resource(show_spinner=False)
def load_protein_meta() -> Dict[str, dict]:
    return get_protein_metadata(RAW_DIR)


@st.cache_resource(show_spinner=False)
def load_checkpoint(dataset_key: str, model_key: str):
    if model_key == "pytorch_seq_plus_3d":
        path = CHECKPOINTS_DIR / f"{dataset_key}_pytorch_seq_plus_3d.pt"
        return PyTorchEpistasisModel.load(path, device=torch.device("cpu"))
    if model_key == "lightgbm":
        path = CHECKPOINTS_DIR / f"{dataset_key}_lightgbm.joblib"
        return LightGBMEpistasisModel.load(path)
    raise ValueError(f"Unsupported model_key: {model_key}")


def list_deleterious_first_shell_mutations(
    df: pd.DataFrame,
    only_with_2nd_shell_rescues: bool = True,
) -> List[Dict[str, object]]:
    """Return sorted list of deleterious 1st-shell mutations having 2nd-shell candidates."""
    sub = df[
        (df["shell_a"] == "1st")
        & (df["shell_b"] == "2nd")
        & (df["y_a"] < TAU_DEL)
    ]
    rows: List[Dict[str, object]] = []
    for (pos_a, wt_a, mut_a), grp in sub.groupby(["pos_a", "wt_a", "mut_a"], sort=True):
        n_res = int(grp["is_rescue"].sum())
        if only_with_2nd_shell_rescues and n_res == 0:
            continue
        rows.append(
            {
                "pos_a": int(pos_a),
                "wt_a": str(wt_a),
                "mut_a": str(mut_a),
                "label": f"{wt_a}{int(pos_a)}{mut_a}",
                "y_a": float(grp["y_a"].mean()),
                "n_candidates": int(len(grp)),
                "n_2nd_rescues": n_res,
            }
        )
    rows.sort(key=lambda r: (-int(r["n_2nd_rescues"]), int(r["pos_a"]), str(r["mut_a"])))
    return rows


def rank_second_shell_rescues(
    df: pd.DataFrame,
    store: FeatureStore,
    model,
    pos_a: int,
    mut_a: str,
) -> pd.DataFrame:
    """Rank all 2nd-shell candidate partners for deleterious 1st-shell mutation (pos_a, mut_a)."""
    cand = df[
        (df["pos_a"] == pos_a)
        & (df["mut_a"] == mut_a)
        & (df["shell_a"] == "1st")
        & (df["shell_b"] == "2nd")
    ].copy().reset_index(drop=True)
    if cand.empty:
        return pd.DataFrame()

    bundle = store.build_features(cand)
    preds = model.predict(cand, bundle)

    out = pd.DataFrame(
        {
            "pos_a": cand["pos_a"].astype(int),
            "wt_a": cand["wt_a"].astype(str),
            "mut_a": cand["mut_a"].astype(str),
            "pos_b": cand["pos_b"].astype(int),
            "wt_b": cand["wt_b"].astype(str),
            "mut_b": cand["mut_b"].astype(str),
            "rescue_mut": cand["wt_b"].astype(str) + cand["pos_b"].astype(str) + cand["mut_b"].astype(str),
            "pred_y_ab": preds.y_ab_pred,
            "pred_delta_epi": preds.delta_epi_pred,
            "y_add": cand["y_a"] + cand["y_b"] - cand["y_wt"],
            "y_a": cand["y_a"],
            "y_b": cand["y_b"],
            "y_b_source": "Measured",
            "pair_status": "Measured",
            "cb_dist_A": bundle.geom[:, 0],
            "min_heavy_dist_A": bundle.geom[:, 1],
            "dist_site_a_A": bundle.geom[:, 2],
            "dist_site_b_A": bundle.geom[:, 3],
            "sasa_b_A2": bundle.geom[:, 5],
            "exp_y_ab": cand["y_ab"],
            "exp_delta_epi": cand["delta_epi"],
            "exp_is_rescue": cand["is_rescue"].astype(int),
        }
    )
    out = out.sort_values("pred_y_ab", ascending=False, kind="mergesort").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def _fit_llr_to_single_fitness(
    df: pd.DataFrame,
    llr_map: Dict[Tuple[int, str], float],
) -> Tuple[float, float, float]:
    """Fit a bounded, non-negative linear calibration from ESM-2 LLR -> single-mutant y_B.

    Used strictly as a transparent proxy for unmeasured 2nd-shell PDB sites (e.g., novel
    positions in CTX-M-14 and TrpB where no experimental y_B was collected). Measured
    2nd-shell single mutants always use their true experimental y_B.
    """
    singles: Dict[Tuple[int, str], List[float]] = {}
    for p_col, m_col, y_col in [("pos_a", "mut_a", "y_a"), ("pos_b", "mut_b", "y_b")]:
        for p, m, y in zip(df[p_col].astype(int), df[m_col].astype(str), df[y_col].to_numpy(dtype=np.float64)):
            singles.setdefault((p, m), []).append(float(y))

    xs: List[float] = []
    ys: List[float] = []
    for k, vals in singles.items():
        if k in llr_map:
            xs.append(float(llr_map[k]))
            ys.append(float(np.mean(vals)))

    if len(xs) < 5:
        return 0.0, 0.0, -2.0
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    y_floor = float(np.quantile(y_arr, 0.02))
    if float(np.std(x_arr)) < 1e-6:
        return 0.0, float(np.median(y_arr)), y_floor
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    if slope < 0.0:
        return 0.0, float(np.median(y_arr)), y_floor
    return float(slope), float(intercept), y_floor


def rank_virtual_second_shell_rescues(
    df: pd.DataFrame,
    store: FeatureStore,
    model,
    dataset_key: str,
    pos_a: int,
    mut_a: str,
    *,
    rank_by: str = "pred_y_ab",
    only_untested: bool = False,
) -> pd.DataFrame:
    """Virtually screen ALL PDB 2nd-shell positions x all 19 AAs for 1st-shell mutant (pos_a, mut_a)."""
    protein = DATASET_TO_PROTEIN[dataset_key]
    if not store.has_virtual_2nd_shell(protein):
        return rank_second_shell_rescues(df, store, model, pos_a=pos_a, mut_a=mut_a)

    vcache = store.get_virtual_2nd_shell(protein)
    second_shell_wt: Dict[int, str] = vcache["second_shell_wt"]
    all_2nd_muts: List[Tuple[int, str]] = vcache["mut_keys"]
    v_llr_map: Dict[Tuple[int, str], float] = vcache["masked_llr"]

    # Retrieve WT amino acid, y_a, and y_wt for the chosen 1st-shell mutation
    ref_rows = df[
        (df["pos_a"] == int(pos_a))
        & (df["mut_a"] == str(mut_a))
        & (df["shell_a"] == "1st")
        & (df["shell_b"] == "2nd")
        & (df["y_a"] < TAU_DEL)
    ]
    if ref_rows.empty:
        ref_rows = df[(df["pos_a"] == int(pos_a)) & (df["mut_a"] == str(mut_a))]
    if ref_rows.empty:
        return pd.DataFrame()
    wt_a = str(ref_rows["wt_a"].iloc[0])
    y_a_val = float(ref_rows["y_a"].mean())
    y_wt_val = float(ref_rows["y_wt"].mean())

    # Lookup measured single-mutant fitness y_B across the dataset
    single_lists: Dict[Tuple[int, str], List[float]] = {}
    for p_col, m_col, y_col in [("pos_a", "mut_a", "y_a"), ("pos_b", "mut_b", "y_b")]:
        for p, m, y in zip(df[p_col].astype(int), df[m_col].astype(str), df[y_col].to_numpy(dtype=np.float64)):
            single_lists.setdefault((p, m), []).append(float(y))
    measured_singles: Dict[Tuple[int, str], float] = {k: float(np.mean(v)) for k, v in single_lists.items()}

    # Lookup experimentally measured double mutants for this specific (pos_a, mut_a)
    meas_doubles: Dict[Tuple[int, str], Tuple[float, float, float, float, int]] = {}
    meas_sub = df[
        (df["pos_a"] == int(pos_a))
        & (df["mut_a"] == str(mut_a))
        & (df["shell_a"] == "1st")
        & (df["shell_b"] == "2nd")
    ]
    for _, row in meas_sub.iterrows():
        meas_doubles[(int(row["pos_b"]), str(row["mut_b"]))] = (
            float(row["y_a"]),
            float(row["y_b"]),
            float(row["y_ab"]),
            float(row["delta_epi"]),
            int(row["is_rescue"]),
        )

    # Calibrate ESM-2 LLR -> y_B proxy strictly for unmeasured 2nd-shell PDB sites
    base_esm = store._get_esm2(protein)
    slope, intercept, y_floor = _fit_llr_to_single_fitness(df, base_esm["masked_llr"])

    records: List[Dict[str, Any]] = []
    for pb, mb in all_2nd_muts:
        wb = str(second_shell_wt[pb])
        key = (int(pb), str(mb))
        if key in meas_doubles:
            ya_row, yb_val, exp_y_ab, exp_depi, exp_res = meas_doubles[key]
            pair_status = "Measured"
            yb_source = "Measured"
        elif key in measured_singles:
            ya_row = y_a_val
            yb_val = measured_singles[key]
            exp_y_ab = np.nan
            exp_depi = np.nan
            exp_res = 0
            pair_status = "Novel pair"
            yb_source = "Measured"
        else:
            ya_row = y_a_val
            llr_val = float(v_llr_map[key])
            yb_val = float(np.clip(slope * llr_val + intercept, y_floor, 0.0))
            exp_y_ab = np.nan
            exp_depi = np.nan
            exp_res = 0
            pair_status = "Novel site"
            yb_source = "ESM-2 est."

        if only_untested and pair_status == "Measured":
            continue

        records.append(
            {
                "dataset": dataset_key,
                "pos_a": int(pos_a),
                "pos_b": int(pb),
                "wt_a": wt_a,
                "wt_b": wb,
                "mut_a": str(mut_a),
                "mut_b": str(mb),
                "shell_a": "1st",
                "shell_b": "2nd",
                "shell_pair": "1st-2nd",
                "y_wt": y_wt_val,
                "y_a": ya_row,
                "y_b": yb_val,
                "y_b_source": yb_source,
                "pair_status": pair_status,
                "exp_y_ab": exp_y_ab,
                "exp_delta_epi": exp_depi,
                "exp_is_rescue": exp_res,
            }
        )

    if not records:
        return pd.DataFrame()

    cand = pd.DataFrame(records)
    bundle = store.build_features(cand)
    preds = model.predict(cand, bundle)

    out = pd.DataFrame(
        {
            "pos_a": cand["pos_a"].astype(int),
            "wt_a": cand["wt_a"].astype(str),
            "mut_a": cand["mut_a"].astype(str),
            "pos_b": cand["pos_b"].astype(int),
            "wt_b": cand["wt_b"].astype(str),
            "mut_b": cand["mut_b"].astype(str),
            "rescue_mut": cand["wt_b"].astype(str) + cand["pos_b"].astype(str) + cand["mut_b"].astype(str),
            "pred_y_ab": preds.y_ab_pred,
            "pred_delta_epi": preds.delta_epi_pred,
            "y_add": cand["y_a"] + cand["y_b"] - cand["y_wt"],
            "y_a": cand["y_a"],
            "y_b": cand["y_b"],
            "y_b_source": cand["y_b_source"].astype(str),
            "pair_status": cand["pair_status"].astype(str),
            "cb_dist_A": bundle.geom[:, 0],
            "min_heavy_dist_A": bundle.geom[:, 1],
            "dist_site_a_A": bundle.geom[:, 2],
            "dist_site_b_A": bundle.geom[:, 3],
            "sasa_b_A2": bundle.geom[:, 5],
            "exp_y_ab": cand["exp_y_ab"],
            "exp_delta_epi": cand["exp_delta_epi"],
            "exp_is_rescue": cand["exp_is_rescue"].astype(int),
        }
    )
    sort_col = "pred_delta_epi" if rank_by == "pred_delta_epi" else "pred_y_ab"
    out = out.sort_values(sort_col, ascending=False, kind="mergesort").reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


@st.cache_data(max_entries=256, show_spinner=False)
def cached_rank_second_shell_rescues(
    dataset_key: str,
    model_key: str,
    pos_a: int,
    mut_a: str,
    screen_mode: str = "dms",
    rank_by: str = "pred_y_ab",
    only_untested: bool = False,
) -> pd.DataFrame:
    """Cache 2nd-shell rescue predictions (DMS or full PDB virtual screen)."""
    df = load_dataset(dataset_key)
    store = load_feature_store()
    model = load_checkpoint(dataset_key, model_key)
    if screen_mode == "virtual":
        return rank_virtual_second_shell_rescues(
            df,
            store,
            model,
            dataset_key=dataset_key,
            pos_a=pos_a,
            mut_a=mut_a,
            rank_by=rank_by,
            only_untested=only_untested,
        )
    return rank_second_shell_rescues(df, store, model, pos_a=pos_a, mut_a=mut_a)


@st.cache_data(max_entries=256, show_spinner=False)
def cached_model_agreement(
    dataset_key: str,
    pos_a: int,
    mut_a: str,
    screen_mode: str = "dms",
    rank_by: str = "pred_y_ab",
    only_untested: bool = False,
) -> pd.DataFrame:
    """Compare PyTorch, LightGBM, and Additive rankings side by side for the same 1st-shell mutant."""
    r_pt = cached_rank_second_shell_rescues(
        dataset_key,
        "pytorch_seq_plus_3d",
        pos_a,
        mut_a,
        screen_mode=screen_mode,
        rank_by=rank_by,
        only_untested=only_untested,
    )
    r_lgb = cached_rank_second_shell_rescues(
        dataset_key,
        "lightgbm",
        pos_a,
        mut_a,
        screen_mode=screen_mode,
        rank_by=rank_by,
        only_untested=only_untested,
    )
    if r_pt.empty or r_lgb.empty:
        return pd.DataFrame()

    add_order = r_pt.sort_values("y_add", ascending=False, kind="mergesort").reset_index(drop=True)
    add_rank_map = {
        (int(r["pos_b"]), str(r["mut_b"])): idx + 1 for idx, r in add_order.iterrows()
    }

    merged = r_pt[
        [
            "pos_b",
            "mut_b",
            "rescue_mut",
            "pair_status",
            "rank",
            "pred_y_ab",
            "pred_delta_epi",
            "y_add",
            "exp_y_ab",
            "exp_delta_epi",
            "exp_is_rescue",
        ]
    ].rename(
        columns={
            "rank": "pytorch_rank",
            "pred_y_ab": "pytorch_y_ab",
            "pred_delta_epi": "pytorch_delta_epi",
        }
    ).merge(
        r_lgb[["pos_b", "mut_b", "rank", "pred_y_ab", "pred_delta_epi"]].rename(
            columns={
                "rank": "lightgbm_rank",
                "pred_y_ab": "lightgbm_y_ab",
                "pred_delta_epi": "lightgbm_delta_epi",
            }
        ),
        on=["pos_b", "mut_b"],
    )
    merged["additive_rank"] = [
        add_rank_map[(int(pb), str(mb))] for pb, mb in zip(merged["pos_b"], merged["mut_b"])
    ]
    merged["pytorch_gain_vs_add"] = merged["additive_rank"] - merged["pytorch_rank"]
    return merged.sort_values("pytorch_rank", kind="mergesort").reset_index(drop=True)


def build_ctxm14_substrate_comparison(
    pos_a: int,
    mut_a: str,
    store: FeatureStore,
    model_key: str,
) -> pd.DataFrame:
    """Compare Ampicillin vs. Cefotaxime 2nd-shell rescue predictions for the same 1st-shell mutant."""
    amp_df = load_dataset("ctxm14_amp")
    ctx_df = load_dataset("ctxm14_ctx")
    amp_model = load_checkpoint("ctxm14_amp", model_key)
    ctx_model = load_checkpoint("ctxm14_ctx", model_key)

    r_amp = rank_second_shell_rescues(amp_df, store, amp_model, pos_a=pos_a, mut_a=mut_a)
    r_ctx = rank_second_shell_rescues(ctx_df, store, ctx_model, pos_a=pos_a, mut_a=mut_a)
    if r_amp.empty or r_ctx.empty:
        return pd.DataFrame()

    merged = r_amp.merge(
        r_ctx[
            [
                "pos_b",
                "mut_b",
                "rank",
                "pred_y_ab",
                "pred_delta_epi",
                "exp_y_ab",
                "exp_delta_epi",
                "exp_is_rescue",
            ]
        ],
        on=["pos_b", "mut_b"],
        suffixes=("_amp", "_ctx"),
    )
    merged["pred_epi_shift_ctx_minus_amp"] = merged["pred_delta_epi_ctx"] - merged["pred_delta_epi_amp"]
    merged["exp_epi_shift_ctx_minus_amp"] = merged["exp_delta_epi_ctx"] - merged["exp_delta_epi_amp"]

    def _tag(row) -> str:
        a = int(row["exp_is_rescue_amp"]) == 1
        c = int(row["exp_is_rescue_ctx"]) == 1
        if a and c:
            return "Shared (Amp + Ctx)"
        if a:
            return "Amp-only"
        if c:
            return "Ctx-only"
        return "Non-rescue"

    merged["rescue_class"] = merged.apply(_tag, axis=1)
    return merged


@st.cache_data(max_entries=128, show_spinner=False)
def cached_ctxm14_substrate_comparison(
    pos_a: int,
    mut_a: str,
    model_key: str,
) -> pd.DataFrame:
    """Cache Ampicillin vs. Cefotaxime comparison predictions."""
    store = load_feature_store()
    return build_ctxm14_substrate_comparison(pos_a=pos_a, mut_a=mut_a, store=store, model_key=model_key)


@st.cache_data(max_entries=16, show_spinner=False)
def cached_first_shell_sites(dataset_key: str) -> List[Dict[str, Any]]:
    """Cache summary of all 1st-shell residue positions and their deleterious mutations."""
    df = load_dataset(dataset_key)
    return summarize_first_shell_sites(df)


@st.cache_data(max_entries=16, show_spinner=False)
def get_dataset_shell_positions(
    dataset_key: str,
    include_full_pdb_2nd: bool = False,
) -> Tuple[List[int], List[int]]:
    """Return sorted unique 1st-shell and 2nd-shell positions for optional 3D shell overlay."""
    df = load_dataset(dataset_key)
    first_pos = sorted(
        set(df.loc[df["shell_a"] == "1st", "pos_a"].astype(int).tolist())
        | set(df.loc[df["shell_b"] == "1st", "pos_b"].astype(int).tolist())
    )
    second_set = set(df.loc[df["shell_a"] == "2nd", "pos_a"].astype(int).tolist()) | set(
        df.loc[df["shell_b"] == "2nd", "pos_b"].astype(int).tolist()
    )
    if include_full_pdb_2nd:
        store = load_feature_store()
        protein = DATASET_TO_PROTEIN[dataset_key]
        if store.has_virtual_2nd_shell(protein):
            second_set |= set(int(p) for p in store.get_virtual_2nd_shell(protein)["second_shell_positions"])
    return first_pos, sorted(second_set)


def _get_cb_or_ca_xyz(pdb_path: Path, chain_id: str, pdb_resnum: int) -> Tuple[float, float, float]:
    cache = load_pdb_structure_cache(str(pdb_path), chain_id)
    xyz = cache["cb_ca_coords"][int(pdb_resnum)]
    return float(xyz[0]), float(xyz[1]), float(xyz[2])


def _get_ligand_centroid_xyz(
    pdb_path: Path,
    chain_id: str,
    resn: str,
) -> Tuple[float, float, float] | None:
    cache = load_pdb_structure_cache(str(pdb_path), chain_id, ligand_resn=resn)
    centroid = cache["ligand_centroid"]
    if centroid is None:
        return None
    return float(centroid[0]), float(centroid[1]), float(centroid[2])


def get_viewer_pdb_path(dataset_key: str) -> Path:
    """Return the crystal structure PDB path used for 3D visualization."""
    if dataset_key in CTXM14_LIGAND_VIEWER_CFG:
        return RAW_DIR / str(CTXM14_LIGAND_VIEWER_CFG[dataset_key]["pdb_file"])
    protein = DATASET_TO_PROTEIN[dataset_key]
    return load_protein_meta()[protein]["pdb_path"]


def build_py3dmol_html(
    dataset_key: str,
    pos_a: int,
    wt_a: str,
    mut_a: str,
    pos_b: int,
    wt_b: str,
    mut_b: str,
    cb_dist: float,
    width: int = 620,
    height: int = 440,
) -> str:
    """Standalone py3Dmol HTML export helper (retained for backward compatibility)."""
    protein = DATASET_TO_PROTEIN[dataset_key]
    meta = load_protein_meta()[protein]
    pdb_path = get_viewer_pdb_path(dataset_key)
    chain_id: str = meta["chain_id"]
    dms_to_pdb: Dict[int, int] = meta["dms_to_pdb_resnum"]

    pdb_res_a = int(dms_to_pdb[pos_a])
    pdb_res_b = int(dms_to_pdb[pos_b])
    pdb_text = pdb_path.read_text()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")
    view.setBackgroundColor("0x0e1117")
    view.setStyle({}, {})
    view.setStyle(
        {"chain": chain_id, "hetflag": False},
        {"cartoon": {"color": "#90A4AE", "opacity": 0.86}},
    )

    if protein == "ctxm14":
        cat_resi = [int(dms_to_pdb[p]) for p in CTXM14_CATALYTIC_POSITIONS]
        view.addStyle({"chain": chain_id, "resi": cat_resi}, {"stick": {"color": "#FFB74D", "radius": 0.14}})
        lig_cfg = CTXM14_LIGAND_VIEWER_CFG[dataset_key]
        lig_resn = str(lig_cfg["ligand_resn"])
        lig_color = str(lig_cfg["ligand_color"])
        lig_label = str(lig_cfg["ligand_label"])
        label_fg = str(lig_cfg["label_fg"])
        view.setStyle(
            {"chain": chain_id, "resn": lig_resn},
            {"stick": {"color": lig_color, "radius": 0.26}, "sphere": {"color": lig_color, "scale": 0.34}},
        )
        lig_xyz = _get_ligand_centroid_xyz(pdb_path, chain_id, lig_resn)
        if lig_xyz is not None:
            view.addLabel(
                lig_label,
                {
                    "position": {"x": lig_xyz[0], "y": lig_xyz[1], "z": lig_xyz[2]},
                    "backgroundColor": lig_color,
                    "fontColor": label_fg,
                    "fontSize": 12,
                    "backgroundOpacity": 0.92,
                },
            )
    elif protein == "trpb":
        view.setStyle(
            {"chain": chain_id, "resn": "PLP"},
            {"stick": {"color": "#FACC15", "radius": 0.24}, "sphere": {"color": "#FACC15", "scale": 0.30}},
        )
    elif protein in {"gb1", "kras"}:
        partner_chain = meta["partner_chain_id"]
        view.setStyle(
            {"chain": partner_chain, "hetflag": False},
            {"cartoon": {"color": "#64B5F6", "opacity": 0.55}},
        )

    view.addStyle(
        {"chain": chain_id, "resi": pdb_res_a},
        {"stick": {"color": "#FF3B30", "radius": 0.28}, "sphere": {"color": "#FF3B30", "scale": 0.32}},
    )
    view.addStyle(
        {"chain": chain_id, "resi": pdb_res_b},
        {"stick": {"color": "#00E676", "radius": 0.28}, "sphere": {"color": "#00E676", "scale": 0.32}},
    )
    xyz_a = _get_cb_or_ca_xyz(pdb_path, chain_id, pdb_res_a)
    xyz_b = _get_cb_or_ca_xyz(pdb_path, chain_id, pdb_res_b)
    view.addCylinder(
        {
            "start": {"x": xyz_a[0], "y": xyz_a[1], "z": xyz_a[2]},
            "end": {"x": xyz_b[0], "y": xyz_b[1], "z": xyz_b[2]},
            "radius": 0.09,
            "dashed": True,
            "color": "#ECEFF1",
        }
    )
    view.zoomTo({"chain": chain_id, "resi": [pdb_res_a, pdb_res_b]})
    return view._make_html()


def _build_substrate_class_by_pos(comp_df: pd.DataFrame) -> Dict[int, str]:
    """Summarize strongest substrate rescue class per 2nd-shell position for 3D coloring."""
    priority = {"Shared (Amp + Ctx)": 3, "Ctx-only": 2, "Amp-only": 1, "Non-rescue": 0}
    out: Dict[int, str] = {}
    if comp_df.empty:
        return out
    for pb, grp in comp_df.groupby("pos_b"):
        best_cls = max(grp["rescue_class"].astype(str).tolist(), key=lambda c: priority.get(c, 0))
        out[int(pb)] = best_cls
    return out


@st.fragment
def render_candidates_and_viewer(
    *,
    dataset_key: str,
    model_key: str,
    pos_a: int,
    wt_a: str,
    mut_a: str,
    mut_a_label: str,
    ranked_df: pd.DataFrame,
    top_df: pd.DataFrame,
    top_k: int,
    table_header_slot: Any,
    table_group_slot: Any,
    table_export_slot: Any,
    table_body_slot: Any,
    focus_select_slot: Any,
    viewer_body_slot: Any,
    charts_slot: Any,
    substrate_class_by_pos: Optional[Dict[int, str]] = None,
    screen_mode: str = "dms",
    rank_by: str = "pred_y_ab",
    only_untested: bool = False,
) -> None:
    """Interactive site/mutation table, persistent multi-residue 3D viewer, and per-site analytics."""
    protein = DATASET_TO_PROTEIN[dataset_key]
    top_df = top_df.reset_index(drop=True)
    sites_all_df = summarize_second_shell_sites(ranked_df, rank_by=rank_by)
    top_sites_df = sites_all_df.head(top_k).reset_index(drop=True)

    st.session_state.setdefault("recenter_seq", 0)
    st.session_state.setdefault("focused_cand_idx", 0)
    st.session_state.setdefault("focus_cand_select", 0)
    st.session_state.setdefault("compared_cand_indices", [])
    st.session_state.setdefault("prev_table_rows", [])

    # Read grouping mode cleanly before rendering 3D viewer and table (both full-width, zero clipping)
    view_mode = st.session_state.get("table_view_mode") or "by_site"
    if view_mode not in {"by_site", "all_muts"}:
        view_mode = "by_site"

    is_site_mode = view_mode == "by_site" and not top_sites_df.empty
    active_df = top_sites_df if is_site_mode else top_df
    ctx_key = (
        dataset_key,
        model_key,
        int(pos_a),
        str(mut_a),
        int(top_k),
        view_mode,
        screen_mode,
        rank_by,
        bool(only_untested),
    )
    if st.session_state.get("viewer_ctx_key") != ctx_key:
        st.session_state["viewer_ctx_key"] = ctx_key
        st.session_state["focused_cand_idx"] = 0
        st.session_state["focus_cand_select"] = 0
        st.session_state["compared_cand_indices"] = []
        st.session_state["prev_table_rows"] = []

    pos_b_to_best_idx: Dict[int, int] = {}
    for row_idx, row in active_df.iterrows():
        pb = int(row["pos_b"])
        if pb not in pos_b_to_best_idx:
            pos_b_to_best_idx[pb] = int(row_idx)

    def _on_focus_select_change() -> None:
        st.session_state["focused_cand_idx"] = int(st.session_state["focus_cand_select"])

    def _on_3d_residue_click() -> None:
        viewer_state = st.session_state.get("mol3d_viewer")
        clicked_pos_b = None
        if isinstance(viewer_state, dict):
            clicked_pos_b = viewer_state.get("clicked_pos_b")
        elif viewer_state is not None:
            clicked_pos_b = getattr(viewer_state, "clicked_pos_b", None)
        if clicked_pos_b is not None:
            pb = int(clicked_pos_b)
            if pb in pos_b_to_best_idx:
                best_idx = pos_b_to_best_idx[pb]
                st.session_state["focused_cand_idx"] = best_idx
                st.session_state["focus_cand_select"] = best_idx

    def _on_3d_first_shell_click() -> None:
        viewer_state = st.session_state.get("mol3d_viewer")
        clicked_mut = None
        if isinstance(viewer_state, dict):
            clicked_mut = viewer_state.get("clicked_first_shell_mut")
        elif viewer_state is not None:
            clicked_mut = getattr(viewer_state, "clicked_first_shell_mut", None)
        if clicked_mut:
            target_mut = str(clicked_mut)
            # Ensure the clicked 1st-shell mutant is visible even if it has 0 known 2nd-shell rescues
            fs_sites = cached_first_shell_sites(dataset_key)
            has_rescue = any(
                any(m["mut"] == target_mut and int(m["n_2nd_rescues"]) > 0 for m in s["top_deleterious"])
                for s in fs_sites
            )
            if not has_rescue and st.session_state.get("only_rescued", True):
                st.session_state["only_rescued"] = False
            st.session_state["mut"] = target_mut
            st.rerun(scope="app")

    # Candidate Table Card: Grouping toggle, header, CSV export, and selectable dataframe
    with table_group_slot:
        chosen_mode = st.segmented_control(
            "Grouping",
            options=["by_site", "all_muts"],
            default="by_site",
            format_func=lambda v: {"by_site": "By residue site", "all_muts": "All mutations"}[v],
            key="table_view_mode",
        )

    # If user just toggled grouping in this run, sync active_df immediately
    effective_mode = chosen_mode or "by_site"
    if effective_mode != view_mode:
        view_mode = effective_mode
        is_site_mode = view_mode == "by_site" and not top_sites_df.empty
        active_df = top_sites_df if is_site_mode else top_df
        st.session_state["viewer_ctx_key"] = (
            dataset_key,
            model_key,
            int(pos_a),
            str(mut_a),
            int(top_k),
            view_mode,
            screen_mode,
            rank_by,
            bool(only_untested),
        )
        st.session_state["focused_cand_idx"] = 0
        st.session_state["focus_cand_select"] = 0
        st.session_state["compared_cand_indices"] = []
        st.session_state["prev_table_rows"] = []
        pos_b_to_best_idx = {}
        for row_idx, row in active_df.iterrows():
            pb = int(row["pos_b"])
            if pb not in pos_b_to_best_idx:
                pos_b_to_best_idx[pb] = int(row_idx)

    with table_header_slot:
        mode_tag = " (virtual screen — all PDB 2nd-shell sites)" if screen_mode == "virtual" else ""
        if is_site_mode:
            st.subheader(f"Alterable 2nd-shell residue sites for {mut_a_label}{mode_tag}")
        else:
            st.subheader(f"Top-{top_k} predicted 2nd-shell mutations for {mut_a_label}{mode_tag}")

    with table_export_slot:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="bottom"):
            dl_df = top_sites_df if is_site_mode else top_df
            dl_suffix = (
                f"{'virtual_' if screen_mode == 'virtual' else ''}"
                f"{'sites' if is_site_mode else f'top{top_k}_rescues'}"
            )
            st.download_button(
                "Export CSV",
                data=dl_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{dataset_key}_{mut_a_label}_{dl_suffix}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="content",
                key="download_candidates_csv",
            )

    with table_body_slot:
        theme_type = getattr(getattr(st.context, "theme", None), "type", None) or "dark"

        def _style_status_cell(val: object) -> str:
            s = str(val)
            if theme_type == "light":
                palette = {
                    "Measured": "background-color: rgba(22, 163, 74, 0.16); color: #166534; font-weight: 600;",
                    "Novel pair": "background-color: rgba(2, 132, 199, 0.15); color: #075985; font-weight: 600;",
                    "Novel site": "background-color: rgba(147, 51, 234, 0.15); color: #6B21A8; font-weight: 600;",
                    "ESM-2 est.": "background-color: rgba(147, 51, 234, 0.12); color: #6B21A8; font-weight: 600;",
                }
            else:
                palette = {
                    "Measured": "background-color: rgba(34, 197, 94, 0.22); color: #86EFAC; font-weight: 600;",
                    "Novel pair": "background-color: rgba(56, 189, 248, 0.22); color: #7DD3FC; font-weight: 600;",
                    "Novel site": "background-color: rgba(192, 132, 252, 0.24); color: #D8B4FE; font-weight: 600;",
                    "ESM-2 est.": "background-color: rgba(192, 132, 252, 0.18); color: #D8B4FE; font-weight: 600;",
                }
            return palette.get(s, "")

        if is_site_mode:
            st.caption(
                "One row per unique 2nd-shell position (no duplicate AAs). Select one row to focus in 3D, "
                "or select multiple rows to compare gold distance lines simultaneously."
            )
            site_cols = [
                "site_rank",
                "site_label",
                "best_mut",
                "best_gain_vs_ya",
                "best_pred_delta_epi",
                *(["site_status", "novel_ratio_label"] if screen_mode == "virtual" else []),
                "adv_ratio_label",
                "top_beneficial_aas",
                "cb_dist_A",
                "n_true_rescues",
            ]
            site_disp = top_sites_df[site_cols].rename(
                columns={
                    "site_rank": "Rank",
                    "site_label": "Site",
                    "site_status": "Best Mut Status",
                    "novel_ratio_label": "Virtual Muts",
                    "best_mut": "Best Mut",
                    "best_gain_vs_ya": "Best Gain",
                    "best_pred_delta_epi": "Best Δ_epi",
                    "adv_ratio_label": "Adv. Muts",
                    "top_beneficial_aas": "Beneficial AAs",
                    "cb_dist_A": "Cβ–Cβ (Å)",
                    "n_true_rescues": "True Rescues",
                }
            )
            primary_bg = (
                "rgba(37, 99, 235, 0.08)" if theme_type == "light" else "rgba(59, 130, 246, 0.14)"
            )
            highlight_cols = (
                ["Rank", "Site", "Best Mut", "Best Δ_epi"]
                if rank_by == "pred_delta_epi"
                else ["Rank", "Site", "Best Mut", "Best Gain"]
            )
            site_styled = site_disp.style.set_properties(
                subset=highlight_cols,
                **{"background-color": primary_bg},
            )
            if "Best Mut Status" in site_disp.columns:
                site_styled = site_styled.map(_style_status_cell, subset=["Best Mut Status"])
            table_event = st.dataframe(
                site_styled,
                key="candidate_table_sites",
                on_select="rerun",
                selection_mode="multi-row",
                width="stretch",
                hide_index=True,
                alt=(
                    f"Alterable second-shell residue sites for {mut_a_label} in "
                    f"{DATASET_DISPLAY[dataset_key]}, ranked by predicted rescue score with advantageous mutation counts"
                ),
                column_config={
                    "Rank": st.column_config.NumberColumn(format="%d", pinned=True),
                    "Site": st.column_config.TextColumn(pinned=True),
                    "Best Mut": st.column_config.TextColumn(pinned=True),
                    "Best Gain": st.column_config.NumberColumn(
                        format="%+.3f",
                        pinned=(rank_by != "pred_delta_epi"),
                        help="Predicted fitness gain over the deleterious 1st-shell mutant (ŷ_AB − y_A).",
                    ),
                    "Best Δ_epi": st.column_config.NumberColumn(
                        format="%+.3f",
                        pinned=(rank_by == "pred_delta_epi"),
                        help="Highest model-predicted non-additive epistasis at this site (does not depend on y_B).",
                    ),
                    "Best Mut Status": st.column_config.TextColumn(
                        help="Provenance of the site's top-ranked mutation: Measured (real DMS), Novel pair (virtual double, real y_B), or Novel site (virtual PDB site)."
                    ),
                    "Virtual Muts": st.column_config.TextColumn(
                        help="Number of untested virtual mutations out of all 19 amino acids at this site."
                    ),
                    "Cβ–Cβ (Å)": st.column_config.NumberColumn(format="%.2f"),
                    "True Rescues": st.column_config.NumberColumn(format="%d"),
                },
            )
        else:
            st.caption(
                "Select one row to focus in 3D, or select multiple rows to compare gold distance lines simultaneously."
            )
            mut_cols = [
                "rank",
                "rescue_mut",
                *(["pair_status", "y_b_source"] if screen_mode == "virtual" else []),
                "pred_delta_epi",
                "pred_y_ab",
                "y_add",
                "cb_dist_A",
                "dist_site_b_A",
                "exp_delta_epi",
                "exp_y_ab",
                "exp_is_rescue",
            ]
            display_df = top_df[mut_cols].rename(
                columns={
                    "rank": "Rank",
                    "rescue_mut": "2nd-Shell Mut",
                    "pair_status": "Status",
                    "y_b_source": "y_B Source",
                    "pred_delta_epi": "Pred Δ_epi",
                    "pred_y_ab": "Pred ŷ_AB",
                    "y_add": "Additive y",
                    "cb_dist_A": "Cβ–Cβ (Å)",
                    "dist_site_b_A": "Site Dist (Å)",
                    "exp_delta_epi": "Exp Δ_epi",
                    "exp_y_ab": "Exp y_AB",
                    "exp_is_rescue": "True Rescue",
                }
            )
            is_measured = top_df["exp_y_ab"].notna()
            display_df["True Rescue"] = [
                ("YES" if int(r) == 1 else "no") if bool(m) else "—"
                for r, m in zip(top_df["exp_is_rescue"], is_measured)
            ]
            mut_render_obj: Any = display_df
            if screen_mode == "virtual":
                style_cols = [c for c in ["Status", "y_B Source"] if c in display_df.columns]
                if style_cols:
                    mut_render_obj = display_df.style.map(_style_status_cell, subset=style_cols)
            table_event = st.dataframe(
                mut_render_obj,
                key="candidate_table",
                on_select="rerun",
                selection_mode="multi-row",
                width="stretch",
                hide_index=True,
                alt=(
                    f"Ranked top {top_k} predicted second-shell rescue candidates for "
                    f"{mut_a_label} in {DATASET_DISPLAY[dataset_key]}"
                ),
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="%d", pinned=True),
                    "2nd-Shell Mut": st.column_config.TextColumn("2nd-Shell Mut", pinned=True),
                    "Pred Δ_epi": st.column_config.NumberColumn("Pred Δ_epi", format="%+.3f"),
                    "Pred ŷ_AB": st.column_config.NumberColumn("Pred ŷ_AB", format="%+.3f"),
                    "Additive y": st.column_config.NumberColumn("Additive y", format="%+.3f"),
                    "Cβ–Cβ (Å)": st.column_config.NumberColumn("Cβ–Cβ (Å)", format="%.2f"),
                    "Site Dist (Å)": st.column_config.NumberColumn("Site Dist (Å)", format="%.2f"),
                    "Exp Δ_epi": st.column_config.NumberColumn("Exp Δ_epi", format="%+.3f"),
                    "Exp y_AB": st.column_config.NumberColumn("Exp y_AB", format="%+.3f"),
                },
            )

        selected_rows = [int(i) for i in table_event.selection.rows if 0 <= int(i) < len(active_df)]
        prev_rows = st.session_state.get("prev_table_rows", [])
        if selected_rows != prev_rows:
            st.session_state["prev_table_rows"] = selected_rows
            if selected_rows:
                st.session_state["focused_cand_idx"] = selected_rows[0]
                st.session_state["focus_cand_select"] = selected_rows[0]
                st.session_state["compared_cand_indices"] = selected_rows[1:]
            else:
                st.session_state["compared_cand_indices"] = []

    # Card 2 (Full-width): Focused 2nd-shell selector + 3D viewer controls & canvas
    color_options = ["rank", "epistasis"]
    if screen_mode == "virtual":
        color_options.append("source")
    if protein == "ctxm14":
        color_options.append("substrate")
    color_labels = {
        "rank": "Rank",
        "epistasis": "Pred Δ_epi",
        "source": "Real vs. Virtual",
        "substrate": "Substrate",
    }
    if (
        "viewer_color_mode" in st.session_state
        and st.session_state["viewer_color_mode"] not in color_options
    ):
        del st.session_state["viewer_color_mode"]

    with focus_select_slot:
        cur_sel = max(0, min(int(st.session_state["focus_cand_select"]), len(active_df) - 1))
        if st.session_state["focus_cand_select"] != cur_sel:
            st.session_state["focus_cand_select"] = cur_sel

        if is_site_mode:
            st.selectbox(
                "Focused 2nd-shell residue site",
                options=list(range(len(top_sites_df))),
                key="focus_cand_select",
                on_change=_on_focus_select_change,
                format_func=lambda i: (
                    f"Site #{int(top_sites_df.iloc[i]['site_rank'])}: {top_sites_df.iloc[i]['site_label']} — "
                    f"{top_sites_df.iloc[i]['adv_ratio_label']} advantageous "
                    f"(best {top_sites_df.iloc[i]['best_mut']}, Δ̂_epi={float(top_sites_df.iloc[i]['best_pred_delta_epi']):+.2f})"
                ),
            )
        else:
            st.selectbox(
                "Focused 2nd-shell candidate",
                options=list(range(len(top_df))),
                key="focus_cand_select",
                on_change=_on_focus_select_change,
                format_func=lambda i: (
                    f"Rank #{int(top_df.iloc[i]['rank'])}: {top_df.iloc[i]['rescue_mut']} "
                    f"(Cβ–Cβ {float(top_df.iloc[i]['cb_dist_A']):.2f} Å, "
                    f"Δ̂_epi={float(top_df.iloc[i]['pred_delta_epi']):+.2f})"
                ),
            )

    with viewer_body_slot:
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
            color_mode = st.segmented_control(
                "Color 2nd-shell by",
                options=color_options,
                default="rank",
                format_func=lambda c: color_labels[c],
                key="viewer_color_mode",
            )
            if color_mode is None:
                color_mode = "rank"

            with st.container(horizontal=True, vertical_alignment="bottom", width="content"):
                with st.popover("Overlays", icon=":material/tune:"):
                    show_all_first_shell = st.toggle(
                        "Show all 1st-shell AAs",
                        value=True,
                        key="show_all_first_shell",
                    )
                    show_all_labels = st.toggle(
                        "Show all site labels",
                        value=True,
                        key="show_all_labels",
                    )
                    show_all_distances = st.toggle(
                        "Show all distance lines",
                        value=False,
                        key="show_all_distances",
                    )
                    show_surface = st.toggle(
                        "Active-site pocket surface",
                        value=False,
                        key="show_surface",
                    )
                    show_all_shells = st.toggle(
                        "Overlay all 1st & 2nd shells",
                        value=False,
                        key="show_all_shells",
                    )
                    spin_enabled = st.toggle(
                        "Gentle auto-spin",
                        value=False,
                        key="spin_enabled",
                    )
                if st.button(
                    "Recenter",
                    key="recenter_view_btn",
                    icon=":material/center_focus_strong:",
                    help="Smoothly recenter the 3D camera on the active mutation pair",
                ):
                    st.session_state["recenter_seq"] = int(st.session_state["recenter_seq"]) + 1

        focused_idx = max(0, min(int(st.session_state["focused_cand_idx"]), len(active_df) - 1))
        compared_indices = [
            i
            for i in st.session_state.get("compared_cand_indices", [])
            if 0 <= i < len(active_df) and i != focused_idx
        ]
        meta = load_protein_meta()[protein]
        pdb_path = get_viewer_pdb_path(dataset_key)
        lig_cfg = CTXM14_LIGAND_VIEWER_CFG.get(dataset_key)
        first_shells, second_shells = get_dataset_shell_positions(
            dataset_key,
            include_full_pdb_2nd=(screen_mode == "virtual"),
        )
        first_shell_summaries = cached_first_shell_sites(dataset_key)

        if is_site_mode:
            focused_pos_b = int(top_sites_df.iloc[focused_idx]["pos_b"])
            focused_wt_b = str(top_sites_df.iloc[focused_idx]["wt_b"])
            compared_pos_list = [int(top_sites_df.iloc[i]["pos_b"]) for i in compared_indices]
            display_pos_list = [int(p) for p in top_sites_df["pos_b"].tolist()]
            payload = build_viewer_payload(
                dataset_key=dataset_key,
                top_df=top_df,
                focused_idx=0,
                pos_a=pos_a,
                wt_a=wt_a,
                mut_a=mut_a,
                meta=meta,
                pdb_path=pdb_path,
                full_ranked_df=ranked_df,
                display_pos_b=display_pos_list,
                focused_pos_b_override=focused_pos_b,
                compared_pos_b=compared_pos_list,
                ligand_cfg=lig_cfg,
                color_mode=color_mode,
                substrate_class_by_pos=substrate_class_by_pos,
                all_first_shell_dms=first_shells,
                all_second_shell_dms=second_shells,
                first_shell_site_summaries=first_shell_summaries,
                show_all_first_shell=show_all_first_shell,
                show_all_labels=show_all_labels,
                show_all_distances=show_all_distances,
                show_surface=show_surface,
                show_all_shells=show_all_shells,
                spin_enabled=spin_enabled,
                recenter_seq=int(st.session_state["recenter_seq"]),
                rank_by=rank_by,
                screen_mode=screen_mode,
            )
        else:
            insp = top_df.iloc[focused_idx]
            focused_pos_b = int(insp["pos_b"])
            focused_wt_b = str(insp["wt_b"])
            payload = build_viewer_payload(
                dataset_key=dataset_key,
                top_df=top_df,
                focused_idx=focused_idx,
                pos_a=pos_a,
                wt_a=wt_a,
                mut_a=mut_a,
                meta=meta,
                pdb_path=pdb_path,
                full_ranked_df=ranked_df,
                ligand_cfg=lig_cfg,
                compared_indices=compared_indices,
                color_mode=color_mode,
                substrate_class_by_pos=substrate_class_by_pos,
                all_first_shell_dms=first_shells,
                all_second_shell_dms=second_shells,
                first_shell_site_summaries=first_shell_summaries,
                show_all_first_shell=show_all_first_shell,
                show_all_labels=show_all_labels,
                show_all_distances=show_all_distances,
                show_surface=show_surface,
                show_all_shells=show_all_shells,
                spin_enabled=spin_enabled,
                recenter_seq=int(st.session_state["recenter_seq"]),
                rank_by=rank_by,
                screen_mode=screen_mode,
            )

        render_persistent_mol3d_viewer(
            payload,
            key="mol3d_viewer",
            on_clicked_pos_b_change=_on_3d_residue_click,
            on_clicked_first_shell_mut_change=_on_3d_first_shell_click,
        )

        pdb_name = pdb_path.name
        n_first_sites = len(payload["first_shell_sites"])
        n_unique_sites = len(payload["second_shell_sites"])
        rank_note = (
            "**Bright green** = focused | **Gold** = compared | **Emerald** = Real DMS | "
            "**Sky blue** = Novel pair (real y_B) | **Violet** = Novel site (ESM-2 y_B) | **Slate** = neutral"
            if screen_mode == "virtual"
            else "**Bright green** = focused 2nd-shell | **Gold** = compared | **Mint/teal** = beneficial 2nd-shell | **Slate** = neutral"
        )
        mode_note = {
            "rank": rank_note,
            "source": (
                "**Emerald** = Measured (Real DMS) | **Sky blue** = Novel pair (real y_B) | "
                "**Violet** = Novel site (ESM-2 est. y_B)"
            ),
            "epistasis": (
                f"**Color ramp (indigo → teal → emerald → gold)** = best Pred Δ_epi "
                f"({payload['epi_range'][0]:+.2f} to {payload['epi_range'][1]:+.2f})"
            ),
            "substrate": "**Green** = Shared (Amp + Ctx) | **Blue** = Amp-only | **Orange** = Ctx-only | **Slate** = Non-rescue",
        }[payload["color_mode"]]
        context_note = {
            "ctxm14_amp": "**Yellow** = Ampicillin (`AIX`); amber sticks = catalytic quartet.",
            "ctxm14_ctx": "**Yellow** = Cefotaxime (`CE3`); amber sticks = catalytic quartet.",
            "trpb": "**Yellow** = PLP cofactor.",
            "gb1": "**Blue** ribbon = IgG-Fc partner chain (Chain A).",
            "kras_raf1": "**Blue** ribbon = bound RAF1 RBD (Chain B); **yellow** = bound GTP analog (`GNP`).",
        }[dataset_key]
        st.caption(
            f"PDB `{pdb_name}` ({n_first_sites} 1st-shell & {n_unique_sites} 2nd-shell sites) | "
            f"**Red** = active 1st-shell `{mut_a_label}` | **Coral** = all other 1st-shell AAs (hover for deleterious muts, click to switch query) | "
            f"{mode_note} (`★` = true rescue, `◇` = virtual) | {context_note}"
        )

    # Fragment-synced Deep-Dive Analytics row (tracks focused 2nd-shell position immediately)
    with charts_slot:
        col_aa, col_cmp = st.columns(2)

        with col_aa:
            with st.container(border=True):
                st.subheader(f"Amino-acid substitution profile at 2nd-shell site {focused_wt_b}{focused_pos_b}")
                aa_opt, aa_df = build_position_aa_profile_option(ranked_df, pos_b=focused_pos_b)
                if screen_mode == "virtual":
                    n_meas_site = int(aa_df["Exp Δ_epi"].notna().sum())
                    st.caption(
                        f"All {len(aa_df)} amino-acid substitutions at {focused_wt_b}{focused_pos_b} paired with "
                        f"{mut_a_label} ({n_meas_site} experimentally measured, {len(aa_df) - n_meas_site} novel), "
                        "sorted by predicted Δ_epi."
                    )
                else:
                    st.caption(
                        f"All tested mutations at {focused_wt_b}{focused_pos_b} paired with {mut_a_label}, "
                        "sorted by predicted Δ_epi."
                    )
                st.echarts_chart(
                    aa_opt,
                    height=310,
                    key="aa_profile_chart",
                    alt=(
                        f"Predicted epistasis across amino-acid substitutions "
                        f"at second-shell site {focused_wt_b}{focused_pos_b} paired with {mut_a_label}"
                    ),
                )

        with col_cmp:
            with st.container(border=True):
                st.subheader(f"Model agreement: PyTorch vs. LightGBM vs. Additive ({mut_a_label})")
                cmp_all = cached_model_agreement(
                    dataset_key,
                    pos_a=pos_a,
                    mut_a=mut_a,
                    screen_mode=screen_mode,
                    rank_by=rank_by,
                    only_untested=only_untested,
                )
                if not cmp_all.empty:
                    cmp_top = cmp_all.head(min(10, top_k))
                    lifted = cmp_all[(cmp_all["exp_is_rescue"] == 1) & (cmp_all["pytorch_gain_vs_add"] > 0)]
                    if screen_mode == "virtual":
                        st.caption(
                            f"Top-{len(cmp_top)} model agreement across the full PDB 2nd-shell virtual screen "
                            f"(sorted by {'Pred Δ_epi' if rank_by == 'pred_delta_epi' else 'Pred ŷ_AB'})."
                        )
                    else:
                        st.caption(
                            f"Top-{len(cmp_top)} predicted fitness comparison; learned epistasis lifts "
                            f"{len(lifted)} true rescue(s) above the additive baseline rank."
                        )
                    st.echarts_chart(
                        build_model_comparison_option(cmp_top, rank_by=rank_by),
                        height=310,
                        key="model_cmp_chart",
                        alt=(
                            f"Comparison of PyTorch, LightGBM, and Additive predictions "
                            f"for top {len(cmp_top)} second-shell candidates of {mut_a_label}"
                        ),
                    )
                    exp_cmp = st.expander("Rank-delta table (PyTorch vs. LightGBM vs. Additive)", on_change="rerun")
                    if exp_cmp.open:
                        with exp_cmp:
                            cmp_disp = cmp_top[
                                [
                                    "rescue_mut",
                                    "pytorch_rank",
                                    "lightgbm_rank",
                                    "additive_rank",
                                    "pytorch_gain_vs_add",
                                    "pytorch_delta_epi",
                                    "exp_is_rescue",
                                ]
                            ].rename(
                                columns={
                                    "rescue_mut": "2nd-Shell Mut",
                                    "pytorch_rank": "PyTorch Rank",
                                    "lightgbm_rank": "LightGBM Rank",
                                    "additive_rank": "Additive Rank",
                                    "pytorch_gain_vs_add": "Rank Gain vs Add.",
                                    "pytorch_delta_epi": "PyTorch Δ_epi",
                                    "exp_is_rescue": "True Rescue",
                                }
                            )
                            cmp_disp["True Rescue"] = [
                                ("YES" if int(r) == 1 else "no") if bool(m) else "—"
                                for r, m in zip(cmp_top["exp_is_rescue"], cmp_top["exp_y_ab"].notna())
                            ]
                            st.dataframe(
                                cmp_disp,
                                hide_index=True,
                                width="stretch",
                                alt=f"Rank comparison across PyTorch, LightGBM, and Additive models for {mut_a_label}",
                                column_config={
                                    "PyTorch Rank": st.column_config.NumberColumn(format="%d"),
                                    "LightGBM Rank": st.column_config.NumberColumn(format="%d"),
                                    "Additive Rank": st.column_config.NumberColumn(format="%d"),
                                    "Rank Gain vs Add.": st.column_config.NumberColumn(format="%+d"),
                                    "PyTorch Δ_epi": st.column_config.NumberColumn(format="%+.3f"),
                                },
                            )


def render_ctxm14_substrate_section(
    *,
    pos_a: int,
    mut_a: str,
    mut_a_label: str,
    model_key: str,
    top_k: int,
    comp_df: pd.DataFrame,
) -> None:
    """Interactive Ampicillin vs. Cefotaxime ECharts scatter & downloadable shift table."""
    if comp_df.empty:
        return

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3.2, 1.0], vertical_alignment="center")
        with hdr_l:
            st.subheader(f"CTX-M-14 substrate shift: Ampicillin vs. Cefotaxime ({mut_a_label})")
        with hdr_r:
            st.download_button(
                "Export Shift CSV",
                data=comp_df.to_csv(index=False).encode("utf-8"),
                file_name=f"ctxm14_{mut_a_label}_substrate_shift.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="download_shift_csv",
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Amp-only rescues", int((comp_df["rescue_class"] == "Amp-only").sum()))
        m2.metric("Ctx-only rescues", int((comp_df["rescue_class"] == "Ctx-only").sum()))
        m3.metric("Shared (Amp + Ctx) rescues", int((comp_df["rescue_class"] == "Shared (Amp + Ctx)").sum()))

        sc_left, sc_right = st.columns(2)
        pred_opt, pred_df = build_ctxm14_substrate_echarts(comp_df, mode="predicted")
        exp_opt, exp_df = build_ctxm14_substrate_echarts(comp_df, mode="experimental")

        with sc_left:
            st.markdown("**Predicted $\\Delta_{\\text{epi}}$ shift** (click any point to inspect)")
            pred_ev = st.echarts_chart(
                pred_opt,
                height=360,
                on_select="rerun",
                key="ctxm14_pred_scatter",
                alt=(
                    f"Interactive scatter plot comparing predicted Ampicillin versus Cefotaxime "
                    f"epistasis for {mut_a_label}, colored by rescue specificity"
                ),
            )
        with sc_right:
            st.markdown("**Experimental $\\Delta_{\\text{epi}}$ shift** (click any point to inspect)")
            exp_ev = st.echarts_chart(
                exp_opt,
                height=360,
                on_select="rerun",
                key="ctxm14_exp_scatter",
                alt=(
                    f"Interactive scatter plot comparing experimental Ampicillin versus Cefotaxime "
                    f"epistasis for {mut_a_label}, colored by rescue specificity"
                ),
            )

        # Show clicked point details if the user selected a point on either scatter chart
        clicked_row = None
        for ev, src_df in [(pred_ev, pred_df), (exp_ev, exp_df)]:
            selected = getattr(ev.selection, "selected", None) if ev is not None else None
            if selected:
                first_sel = selected[0]
                cls_name = first_sel.get("series_name")
                idxs = first_sel.get("data_indices") or []
                if cls_name and idxs:
                    sub = src_df[src_df["rescue_class"] == cls_name].reset_index(drop=True)
                    if 0 <= int(idxs[0]) < len(sub):
                        clicked_row = sub.iloc[int(idxs[0])]
                        break

        if clicked_row is not None:
            st.info(
                f"**{clicked_row['rescue_mut']}** ({clicked_row['rescue_class']}) — "
                f"Amp Rank #{int(clicked_row['rank_amp'])} (Pred Δ_epi {float(clicked_row['pred_delta_epi_amp']):+.3f}, "
                f"Exp {float(clicked_row['exp_delta_epi_amp']):+.3f}) vs. "
                f"Ctx Rank #{int(clicked_row['rank_ctx'])} (Pred Δ_epi {float(clicked_row['pred_delta_epi_ctx']):+.3f}, "
                f"Exp {float(clicked_row['exp_delta_epi_ctx']):+.3f}) | "
                f"Pred Shift (Ctx − Amp): {float(clicked_row['pred_epi_shift_ctx_minus_amp']):+.3f}",
                title="Selected substrate-shift mutation",
                icon=":material/science:",
            )

        comp_table = comp_df.sort_values(
            "exp_epi_shift_ctx_minus_amp", key=lambda s: s.abs(), ascending=False
        ).head(top_k)[
            [
                "rescue_mut",
                "rescue_class",
                "rank_amp",
                "pred_delta_epi_amp",
                "exp_delta_epi_amp",
                "rank_ctx",
                "pred_delta_epi_ctx",
                "exp_delta_epi_ctx",
                "pred_epi_shift_ctx_minus_amp",
            ]
        ].rename(
            columns={
                "rescue_mut": "2nd-Shell Mut",
                "rescue_class": "Substrate Class",
                "rank_amp": "Amp Rank",
                "pred_delta_epi_amp": "Pred Δ_epi (Amp)",
                "exp_delta_epi_amp": "Exp Δ_epi (Amp)",
                "rank_ctx": "Ctx Rank",
                "pred_delta_epi_ctx": "Pred Δ_epi (Ctx)",
                "exp_delta_epi_ctx": "Exp Δ_epi (Ctx)",
                "pred_epi_shift_ctx_minus_amp": "Pred Shift (Ctx - Amp)",
            }
        )
        st.dataframe(
            comp_table,
            width="stretch",
            hide_index=True,
            alt=f"Comparison of Ampicillin and Cefotaxime second-shell rescue ranks and epistasis shifts for {mut_a_label}",
            column_config={
                "Amp Rank": st.column_config.NumberColumn(format="%d"),
                "Pred Δ_epi (Amp)": st.column_config.NumberColumn(format="%+.3f"),
                "Exp Δ_epi (Amp)": st.column_config.NumberColumn(format="%+.3f"),
                "Ctx Rank": st.column_config.NumberColumn(format="%d"),
                "Pred Δ_epi (Ctx)": st.column_config.NumberColumn(format="%+.3f"),
                "Exp Δ_epi (Ctx)": st.column_config.NumberColumn(format="%+.3f"),
                "Pred Shift (Ctx - Amp)": st.column_config.NumberColumn(format="%+.3f"),
            },
        )


def render_benchmark_explorer_tab(active_dataset_key: str) -> None:
    """Lazy-loaded Benchmark, 3D Ablation, Top-K Hit-Rate, and LOPO Explorer tab."""
    tables = load_benchmark_tables()
    bench_df = tables["benchmark"]
    ablation_df = tables["ablation"]
    lopo_df = tables["lopo"]
    topk_df = tables["topk"]

    metric_map = {
        "spearman_delta_epi": "Spearman ρ(Δ_epi)",
        "spearman_y_ab": "Spearman ρ(y_AB)",
        "auprc": "AUPRC",
        "top5_hit_rate": "Top-5 Rescue Hit Rate",
    }

    with st.container(border=True):
        st.subheader("Model performance across generalization regimes")
        b_col1, b_col2 = st.columns([1.4, 2.0], vertical_alignment="bottom")
        with b_col1:
            bench_ds = st.selectbox(
                "Benchmark dataset",
                options=list(DATASET_DISPLAY.keys()),
                index=list(DATASET_DISPLAY.keys()).index(active_dataset_key),
                format_func=lambda k: DATASET_DISPLAY[k],
                key="bench_ds_select",
            )
        with b_col2:
            bench_metric = st.segmented_control(
                "Metric",
                options=list(metric_map.keys()),
                default="spearman_delta_epi",
                format_func=lambda m: metric_map[m],
                key="bench_metric_seg",
            )
            if bench_metric is None:
                bench_metric = "spearman_delta_epi"

        st.echarts_chart(
            build_benchmark_bar_option(
                bench_df,
                dataset_key=bench_ds,
                metric_col=bench_metric,
                metric_label=metric_map[bench_metric],
            ),
            height=360,
            key="bench_bar_chart",
            alt=(
                f"Grouped bar chart comparing all five models on {metric_map[bench_metric]} "
                f"across generalization splits for {DATASET_DISPLAY[bench_ds]}"
            ),
        )

    col_ab, col_tk = st.columns(2)
    with col_ab:
        with st.container(border=True):
            st.subheader("Controlled 3D geometry ablation (Seq-only vs. Seq + 3D)")
            scope_labels = {"all_pairs": "All test pairs", "unseen_1st_2nd": "Unseen 1st–2nd shell pairs"}
            ab_scope = st.segmented_control(
                "Evaluation scope",
                options=["all_pairs", "unseen_1st_2nd"],
                default="unseen_1st_2nd",
                format_func=lambda s: scope_labels[s],
                key="ablation_scope_seg",
            )
            if ab_scope is None:
                ab_scope = "unseen_1st_2nd"

            st.echarts_chart(
                build_ablation_bar_option(ablation_df, scope=ab_scope),
                height=350,
                key="ablation_bar_chart",
                alt=(
                    f"Comparison of sequence-only versus sequence-plus-3D PyTorch models on "
                    f"epistasis Spearman correlation for {scope_labels[ab_scope]}"
                ),
            )

    with col_tk:
        with st.container(border=True):
            st.subheader("Top-K compensatory rescue hit-rate curves")
            tk_c1, tk_c2 = st.columns([1.6, 1.0], vertical_alignment="bottom")
            with tk_c1:
                tk_ds = st.selectbox(
                    "Curve dataset",
                    options=list(DATASET_DISPLAY.keys()),
                    index=list(DATASET_DISPLAY.keys()).index(active_dataset_key),
                    format_func=lambda k: DATASET_DISPLAY[k],
                    key="topk_ds_select",
                )
            with tk_c2:
                tk_split = st.segmented_control(
                    "Split",
                    options=["held_out_rescue", "lopo"],
                    default="held_out_rescue",
                    format_func=lambda s: SPLIT_LABELS[s],
                    key="topk_split_seg",
                )
                if tk_split is None:
                    tk_split = "held_out_rescue"

            st.echarts_chart(
                build_topk_curve_option(topk_df, dataset_key=tk_ds, split_key=tk_split),
                height=350,
                key="topk_curve_chart",
                alt=(
                    f"Top-K rescue hit-rate curves from K equals 1 to 20 across models on "
                    f"{DATASET_DISPLAY[tk_ds]} under {SPLIT_LABELS[tk_split]}"
                ),
            )

    with st.container(border=True):
        lopo_hdr, lopo_dl = st.columns([3.0, 1.0], vertical_alignment="center")
        with lopo_hdr:
            st.subheader("Leave-one-protein-out (LOPO) zero-shot transfer metrics")
        with lopo_dl:
            st.download_button(
                "Export LOPO CSV",
                data=lopo_df.to_csv(index=False).encode("utf-8"),
                file_name="lopo_metrics.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                key="download_lopo_csv",
            )
        lopo_disp = lopo_df[
            [
                "dataset",
                "model",
                "n_test",
                "n_rescues",
                "spearman_y_ab",
                "spearman_delta_epi",
                "auroc",
                "auprc",
                "top5_hit_rate",
                "top10_hit_rate",
            ]
        ].copy()
        lopo_disp["model"] = lopo_disp["model"].map(MODEL_LABELS).fillna(lopo_disp["model"])
        lopo_disp = lopo_disp.rename(
            columns={
                "dataset": "Target Dataset",
                "model": "Model",
                "n_test": "N Test",
                "n_rescues": "Rescues",
                "spearman_y_ab": "ρ(y_AB)",
                "spearman_delta_epi": "ρ(Δ_epi)",
                "auroc": "AUROC",
                "auprc": "AUPRC",
                "top5_hit_rate": "Top-5 Hit",
                "top10_hit_rate": "Top-10 Hit",
            }
        )
        st.dataframe(
            lopo_disp,
            hide_index=True,
            width="stretch",
            alt="Leave-one-protein-out zero-shot cross-protein transfer benchmark metrics across all models",
            column_config={
                "N Test": st.column_config.NumberColumn(format="%d"),
                "Rescues": st.column_config.NumberColumn(format="%d"),
                "ρ(y_AB)": st.column_config.NumberColumn(format="%.4f"),
                "ρ(Δ_epi)": st.column_config.NumberColumn(format="%.4f"),
                "AUROC": st.column_config.NumberColumn(format="%.4f"),
                "AUPRC": st.column_config.NumberColumn(format="%.4f"),
                "Top-5 Hit": st.column_config.NumberColumn(format="%.3f"),
                "Top-10 Hit": st.column_config.NumberColumn(format="%.3f"),
            },
        )


def main() -> None:
    st.set_page_config(
        page_title="FP_MutPred — First-to-Second Shell Compensatory Rescue Recommender",
        layout="wide",
    )

    st.title("First-to-second shell epistasis & compensatory rescue recommender")
    st.caption(
        "Powered by frozen ESM-2 (`esm2_t12_35M_UR50D`) delta embeddings, BioPython 3D PDB geometry, "
        "persistent 3Dmol.js multi-residue visualization, and saved PyTorch / LightGBM checkpoints."
    )

    # Sidebar controls with URL query-param deep linking
    with st.sidebar:
        st.header("Query configuration")
        dataset_key = st.selectbox(
            "Dataset",
            options=list(DATASET_DISPLAY.keys()),
            format_func=lambda k: DATASET_DISPLAY[k],
            index=0,
            key="dataset",
            bind="query-params",
        )
        model_key = st.selectbox(
            "Saved checkpoint model",
            options=list(MODEL_DISPLAY.keys()),
            format_func=lambda k: MODEL_DISPLAY[k],
            index=0,
            key="model",
            bind="query-params",
        )
        screen_mode_raw = st.segmented_control(
            "2nd-shell candidate pool",
            options=["dms", "virtual"],
            default="dms",
            format_func=lambda m: {
                "dms": "Measured DMS",
                "virtual": "Virtual screen (all 19 AAs)",
            }[m],
            key="screen_mode",
            bind="query-params",
            help=(
                "Measured DMS ranks pairs tested in the experimental dataset. "
                "Virtual screen scores ALL 2nd-shell PDB positions x all 19 amino acids, "
                "including novel untested pairs and sites."
            ),
        )
        screen_mode = screen_mode_raw or "dms"

        if screen_mode == "virtual":
            rank_by_raw = st.segmented_control(
                "Rank virtual candidates by",
                options=["pred_y_ab", "pred_delta_epi"],
                default="pred_y_ab",
                format_func=lambda r: {
                    "pred_y_ab": "Pred ŷ_AB",
                    "pred_delta_epi": "Pred Δ_epi",
                }[r],
                key="rank_by",
                bind="query-params",
                help=(
                    "Pred ŷ_AB combines predicted epistasis with single-mutant y_B (measured where available, "
                    "ESM-2 LLR-calibrated proxy at unmeasured PDB sites). Pred Δ_epi ranks purely by learned "
                    "pairwise epistasis without relying on estimated y_B."
                ),
            )
            rank_by = rank_by_raw or "pred_y_ab"
            only_untested = st.toggle(
                "Show novel untested pairs only",
                value=False,
                key="only_untested",
                bind="query-params",
            )
            st.caption(
                "Virtual screen uses frozen ESM-2 delta embeddings + WT PDB 3D geometry for every "
                "2nd-shell residue (5–9 Å). Measured single-mutant y_B is used where available "
                "(100% of GB1, 99.8% of KRAS); unmeasured sites are tagged `Novel site`."
            )
        else:
            rank_by = "pred_y_ab"
            only_untested = False

        only_rescued = st.toggle(
            "Only show 1st-shell mutants with known 2nd-shell rescues",
            value=True,
            key="only_rescued",
            bind="query-params",
        )
        st.caption(
            "Tip: Select the 1st-shell mutation in the 3D viewer bar and Top-K candidates in the table bar. "
            "Query selections sync automatically to the URL so you can bookmark or share any case study."
        )

    tab_rec, tab_bench = st.tabs(
        [
            ":material/biotech: Rescue recommender",
            ":material/analytics: Benchmark & ablations",
        ],
        on_change="rerun",
    )

    if tab_rec.open:
        with tab_rec:
            df = load_dataset(dataset_key)
            mut_options = list_deleterious_first_shell_mutations(
                df, only_with_2nd_shell_rescues=only_rescued
            )
            if not mut_options:
                mut_options = list_deleterious_first_shell_mutations(
                    df, only_with_2nd_shell_rescues=False
                )

            mut_by_label: Dict[str, Dict[str, object]] = {str(opt["label"]): opt for opt in mut_options}
            mut_labels: List[str] = list(mut_by_label.keys())

            default_idx = 0
            pref = DEFAULT_MUTATION_PREFERENCE.get(dataset_key)
            if pref is not None:
                for i, opt in enumerate(mut_options):
                    if (opt["pos_a"], opt["mut_a"]) == pref:
                        default_idx = i
                        break

            # If dataset/filter changed and prior mutation isn't in this dataset, clear stale key cleanly
            if "mut" in st.session_state and st.session_state["mut"] not in mut_by_label:
                del st.session_state["mut"]

            # Reserve visual order: KPI summary -> 3D Viewer card -> Candidate table -> Charts -> Substrate shift
            kpi_slot = st.container()
            viewer_card = st.container(border=True)
            table_card = st.container(border=True)
            charts_slot = st.container()
            substrate_slot = st.container()

            # 3D Viewer card header: 1st-shell mutation dropdown next to Focused 2nd-shell selector
            with viewer_card:
                st.subheader("3D wild-type structure viewer & residue mutation inspector")
                ctrl_mut, ctrl_focus_col = st.columns([1.0, 1.15], vertical_alignment="bottom")
                with ctrl_mut:
                    selected_mut_label = st.selectbox(
                        "Deleterious 1st-shell mutation (y_A < -0.30)",
                        options=mut_labels,
                        index=default_idx,
                        key="mut",
                        bind="query-params",
                        format_func=lambda lbl: (
                            f"{lbl}  (y_A={float(mut_by_label[lbl]['y_a']):.2f} | "
                            f"{int(mut_by_label[lbl]['n_2nd_rescues'])} true 2nd-shell rescues)"
                        ),
                    )
                with ctrl_focus_col:
                    focus_select_slot = st.container()

                viewer_body_slot = st.container()

            # Candidate table card: Grouping toggle beside Top-K slider and right-aligned Export CSV
            with table_card:
                table_header_slot = st.container()
                tbl_grp_col, tbl_topk_col, tbl_exp_col = st.columns(
                    [1.25, 1.35, 1.0], vertical_alignment="bottom"
                )
                with tbl_grp_col:
                    table_group_slot = st.container()
                with tbl_topk_col:
                    top_k = st.slider(
                        "Top-K 2nd-shell candidates",
                        min_value=5,
                        max_value=20,
                        value=10,
                        step=1,
                        key="top_k",
                        bind="query-params",
                    )
                with tbl_exp_col:
                    table_export_slot = st.container()
                table_body_slot = st.container()

            selected_opt = mut_by_label[selected_mut_label]
            pos_a = int(selected_opt["pos_a"])
            wt_a = str(selected_opt["wt_a"])
            mut_a = str(selected_opt["mut_a"])
            mut_a_label = str(selected_opt["label"])

            ranked = cached_rank_second_shell_rescues(
                dataset_key,
                model_key,
                pos_a=pos_a,
                mut_a=mut_a,
                screen_mode=screen_mode,
                rank_by=rank_by,
                only_untested=only_untested,
            )
            if ranked.empty:
                with kpi_slot:
                    st.warning(f"No 2nd-shell partner candidates found for {mut_a_label} in {dataset_key}.")
                return

            top_df = ranked.head(top_k).copy()
            n_true_total = int(ranked["exp_is_rescue"].sum())
            n_true_in_k = int(top_df["exp_is_rescue"].sum())
            top1 = top_df.iloc[0]

            with kpi_slot:
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("1st-shell mutant", mut_a_label, f"y_A = {float(selected_opt['y_a']):.2f} (log10)")
                    if screen_mode == "virtual":
                        n_sites_scanned = int(ranked["pos_b"].nunique())
                        n_novel_total = int((ranked["pair_status"] != "Measured").sum())
                        n_novel_in_k = int((top_df["pair_status"] != "Measured").sum())
                        n_meas_in_k = len(top_df) - n_novel_in_k
                        c2.metric(
                            "Virtual 2nd-shell search space",
                            f"{n_sites_scanned} sites ({len(ranked)} muts)",
                            f"{n_novel_total} novel untested",
                        )
                        c3.metric(
                            "Top-1 predicted 2nd-shell rescue",
                            str(top1["rescue_mut"]),
                            f"Δ̂_epi = {float(top1['pred_delta_epi']):+.2f} | {top1['pair_status']}",
                        )
                        c4.metric(
                            f"Novel vs. measured in Top-{top_k}",
                            f"{n_novel_in_k} novel / {n_meas_in_k} meas.",
                            (
                                f"{n_true_in_k} verified rescue(s) in Top-{top_k}"
                                if n_true_in_k > 0
                                else "Ranked by " + ("Pred Δ_epi" if rank_by == "pred_delta_epi" else "Pred ŷ_AB")
                            ),
                        )
                    else:
                        c2.metric(
                            "1st-shell dist. to active site / Fc",
                            f"{float(top1['dist_site_a_A']):.2f} Å",
                            "1st shell (<5 Å)",
                        )
                        c3.metric(
                            "Top-1 predicted 2nd-shell rescue",
                            str(top1["rescue_mut"]),
                            f"Δ̂_epi = {float(top1['pred_delta_epi']):+.2f} | ŷ_AB = {float(top1['pred_y_ab']):+.2f}",
                        )
                        c4.metric(
                            f"Experimental rescues in Top-{top_k}",
                            f"{n_true_in_k} / {n_true_total}",
                            f"Hit@{top_k}: {'YES' if n_true_in_k > 0 else 'NO'}" if n_true_total > 0 else "0 true rescues",
                        )

            comp_df = (
                cached_ctxm14_substrate_comparison(pos_a, mut_a, model_key)
                if DATASET_TO_PROTEIN[dataset_key] == "ctxm14"
                else pd.DataFrame()
            )
            substrate_class_by_pos = _build_substrate_class_by_pos(comp_df) if not comp_df.empty else None

            render_candidates_and_viewer(
                dataset_key=dataset_key,
                model_key=model_key,
                pos_a=pos_a,
                wt_a=wt_a,
                mut_a=mut_a,
                mut_a_label=mut_a_label,
                ranked_df=ranked,
                top_df=top_df,
                top_k=top_k,
                table_header_slot=table_header_slot,
                table_group_slot=table_group_slot,
                table_export_slot=table_export_slot,
                table_body_slot=table_body_slot,
                focus_select_slot=focus_select_slot,
                viewer_body_slot=viewer_body_slot,
                charts_slot=charts_slot,
                substrate_class_by_pos=substrate_class_by_pos,
                screen_mode=screen_mode,
                rank_by=rank_by,
                only_untested=only_untested,
            )

            if DATASET_TO_PROTEIN[dataset_key] == "ctxm14" and not comp_df.empty:
                with substrate_slot:
                    render_ctxm14_substrate_section(
                        pos_a=pos_a,
                        mut_a=mut_a,
                        mut_a_label=mut_a_label,
                        model_key=model_key,
                        top_k=top_k,
                        comp_df=comp_df,
                    )

    if tab_bench.open:
        with tab_bench:
            render_benchmark_explorer_tab(active_dataset_key=dataset_key)


if __name__ == "__main__":
    main()
