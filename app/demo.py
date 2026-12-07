"""Interactive 1-Page Streamlit Demo: First-to-Second Shell Compensatory Rescue Recommender.

Wired strictly to saved checkpoints in ``results/checkpoints/`` and disk-cached
frozen ESM-2 + 3D PDB geometry features in ``data/cache/``.

Launch locally with:
    streamlit run app/demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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

from app.mol3d_viewer import (
    build_viewer_payload,
    load_pdb_structure_cache,
    render_persistent_mol3d_viewer,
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

DATASET_DISPLAY: Dict[str, str] = {
    "ctxm14_amp": "CTX-M-14 β-Lactamase (Ampicillin)",
    "ctxm14_ctx": "CTX-M-14 β-Lactamase (Cefotaxime)",
    "trpb": "TrpB Active Site (Tm9D8*)",
    "gb1": "GB1 Binding Interface (IgG-Fc)",
}

MODEL_DISPLAY: Dict[str, str] = {
    "pytorch_seq_plus_3d": "PyTorch Pairwise Interaction Net (ESM-2 + 3D Geometry)",
    "lightgbm": "LightGBM Tabular Baseline (AA + Physicochem + 3D)",
}

# Biologically informative default deleterious 1st-shell mutations per dataset
DEFAULT_MUTATION_PREFERENCE: Dict[str, Tuple[int, str]] = {
    "ctxm14_amp": (105, "W"),  # Y105W: showcases N106Y (Amp-only) vs N106Q (Ctx-only) rewiring
    "ctxm14_ctx": (105, "W"),
    "trpb": (228, "G"),        # S228G: rich 2nd-shell (F184) compensatory rescue spectrum
    "gb1": (39, "A"),          # Interface core 1st-shell mutant
}


@st.cache_data(show_spinner=False)
def load_dataset(dataset_key: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{dataset_key}.csv")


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


# Substrate-specific holo crystal structures for the interactive 3D structure viewer
CTXM14_LIGAND_VIEWER_CFG: Dict[str, Dict[str, object]] = {
    "ctxm14_amp": {
        "pdb_file": "7K2Y.pdb",
        "ligand_resn": "AIX",
        "ligand_label": "Ampicillin (AIX)",
        "ligand_color": "#00E5FF",  # Bold cyan
        "label_fg": "#0e1117",
    },
    "ctxm14_ctx": {
        "pdb_file": "4PM5.pdb",
        "ligand_resn": "CE3",
        "ligand_label": "Cefotaxime (CE3)",
        "ligand_color": "#FF2EF5",  # Bold magenta
        "label_fg": "white",
    },
}


@st.cache_data(max_entries=256, show_spinner=False)
def cached_rank_second_shell_rescues(
    dataset_key: str,
    model_key: str,
    pos_a: int,
    mut_a: str,
) -> pd.DataFrame:
    """Cache 2nd-shell rescue predictions so fragment interactions never rerun inference."""
    df = load_dataset(dataset_key)
    store = load_feature_store()
    model = load_checkpoint(dataset_key, model_key)
    return rank_second_shell_rescues(df, store, model, pos_a=pos_a, mut_a=mut_a)


@st.cache_data(max_entries=128, show_spinner=False)
def cached_ctxm14_substrate_comparison(
    pos_a: int,
    mut_a: str,
    model_key: str,
) -> pd.DataFrame:
    """Cache Ampicillin vs. Cefotaxime comparison predictions."""
    store = load_feature_store()
    return build_ctxm14_substrate_comparison(pos_a=pos_a, mut_a=mut_a, store=store, model_key=model_key)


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
    """Build an interactive dark-themed py3Dmol viewer.

    Highlights the deleterious 1st-shell mutation in red, the predicted 2nd-shell rescue
    in green, and—for CTX-M-14—the bound antibiotic molecule (Ampicillin in 7K2Y.pdb in
    cyan; Cefotaxime in 4PM5.pdb in magenta) as bold ball-and-stick inside the active site.
    """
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

    # Hide crystallographic waters/ions by default; render protein ribbon in slate silver
    view.setStyle({}, {})
    view.setStyle(
        {"chain": chain_id, "hetflag": False},
        {"cartoon": {"color": "#90A4AE", "opacity": 0.86}},
    )

    # Structural & bound-ligand context
    if protein == "ctxm14":
        cat_resi = [int(dms_to_pdb[p]) for p in CTXM14_CATALYTIC_POSITIONS]
        view.addStyle(
            {"chain": chain_id, "resi": cat_resi},
            {"stick": {"color": "#FFB74D", "radius": 0.14}},
        )
        lig_cfg = CTXM14_LIGAND_VIEWER_CFG[dataset_key]
        lig_resn = str(lig_cfg["ligand_resn"])
        lig_color = str(lig_cfg["ligand_color"])
        lig_label = str(lig_cfg["ligand_label"])
        label_fg = str(lig_cfg["label_fg"])
        view.setStyle(
            {"chain": chain_id, "resn": lig_resn},
            {
                "stick": {"color": lig_color, "radius": 0.26},
                "sphere": {"color": lig_color, "scale": 0.34},
            },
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
            {
                "stick": {"color": "#FFB300", "radius": 0.24},
                "sphere": {"color": "#FFB300", "scale": 0.30},
            },
        )
        plp_xyz = _get_ligand_centroid_xyz(pdb_path, chain_id, "PLP")
        if plp_xyz is not None:
            view.addLabel(
                "PLP Cofactor",
                {
                    "position": {"x": plp_xyz[0], "y": plp_xyz[1], "z": plp_xyz[2]},
                    "backgroundColor": "#FFB300",
                    "fontColor": "#0e1117",
                    "fontSize": 11,
                    "backgroundOpacity": 0.9,
                },
            )
    elif protein == "gb1":
        partner_chain = meta["partner_chain_id"]
        view.setStyle(
            {"chain": partner_chain, "hetflag": False},
            {"cartoon": {"color": "#64B5F6", "opacity": 0.55}},
        )

    # Highlight deleterious 1st-shell mutation in bold RED
    view.addStyle(
        {"chain": chain_id, "resi": pdb_res_a},
        {"stick": {"color": "#FF3B30", "radius": 0.28}, "sphere": {"color": "#FF3B30", "scale": 0.32}},
    )
    # Highlight top predicted 2nd-shell rescue partner in bold GREEN
    view.addStyle(
        {"chain": chain_id, "resi": pdb_res_b},
        {"stick": {"color": "#00E676", "radius": 0.28}, "sphere": {"color": "#00E676", "scale": 0.32}},
    )

    # 3D dashed cylinder & high-contrast labels between Cb/Ca atoms
    xyz_a = _get_cb_or_ca_xyz(pdb_path, chain_id, pdb_res_a)
    xyz_b = _get_cb_or_ca_xyz(pdb_path, chain_id, pdb_res_b)
    mid = tuple((a + b) / 2.0 for a, b in zip(xyz_a, xyz_b))

    view.addCylinder(
        {
            "start": {"x": xyz_a[0], "y": xyz_a[1], "z": xyz_a[2]},
            "end": {"x": xyz_b[0], "y": xyz_b[1], "z": xyz_b[2]},
            "radius": 0.09,
            "dashed": True,
            "color": "#ECEFF1",
        }
    )
    view.addLabel(
        f"1st-shell: {wt_a}{pos_a}{mut_a}",
        {
            "position": {"x": xyz_a[0], "y": xyz_a[1], "z": xyz_a[2]},
            "backgroundColor": "#D62728",
            "fontColor": "white",
            "fontSize": 12,
            "backgroundOpacity": 0.92,
        },
    )
    view.addLabel(
        f"2nd-shell: {wt_b}{pos_b}{mut_b}",
        {
            "position": {"x": xyz_b[0], "y": xyz_b[1], "z": xyz_b[2]},
            "backgroundColor": "#009E73",
            "fontColor": "white",
            "fontSize": 12,
            "backgroundOpacity": 0.92,
        },
    )
    view.addLabel(
        f"{cb_dist:.2f} Å",
        {
            "position": {"x": mid[0], "y": mid[1], "z": mid[2]},
            "backgroundColor": "#263238",
            "fontColor": "#ECEFF1",
            "fontSize": 11,
            "backgroundOpacity": 0.9,
        },
    )

    if protein == "ctxm14":
        lig_resn = str(CTXM14_LIGAND_VIEWER_CFG[dataset_key]["ligand_resn"])
        view.zoomTo({"or": [{"chain": chain_id, "resi": [pdb_res_a, pdb_res_b]}, {"chain": chain_id, "resn": lig_resn}]})
        view.zoom(0.80)
    else:
        view.zoomTo({"chain": chain_id, "resi": [pdb_res_a, pdb_res_b]})
        view.zoom(0.75)
    return view._make_html()


def plot_substrate_shift_chart(comp_df: pd.DataFrame, mut_label: str) -> plt.Figure:
    """Create a crisp side-by-side Amp vs Ctx predicted & experimental delta_epi scatter plot."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    palette = {
        "Shared (Amp + Ctx)": ("#009E73", "D", 55),
        "Amp-only": ("#0072B2", "o", 45),
        "Ctx-only": ("#D55E00", "^", 50),
        "Non-rescue": ("#B0BEC5", "o", 22),
    }

    for ax, (x_col, y_col, title) in zip(
        axes,
        [
            ("pred_delta_epi_amp", "pred_delta_epi_ctx", f"Predicted Δ_epi Shift ({mut_label})"),
            ("exp_delta_epi_amp", "exp_delta_epi_ctx", f"Experimental Δ_epi Shift ({mut_label})"),
        ],
    ):
        for cls_name in ["Non-rescue", "Amp-only", "Ctx-only", "Shared (Amp + Ctx)"]:
            sub = comp_df[comp_df["rescue_class"] == cls_name]
            if sub.empty:
                continue
            color, marker, size = palette[cls_name]
            ax.scatter(
                sub[x_col],
                sub[y_col],
                c=color,
                marker=marker,
                s=size,
                alpha=0.88 if cls_name != "Non-rescue" else 0.5,
                edgecolors="white" if cls_name != "Shared (Amp + Ctx)" else "black",
                linewidth=0.5,
                label=f"{cls_name} (n={len(sub)})",
                zorder=5 if cls_name != "Non-rescue" else 2,
            )

        # Label top Amp-only and Ctx-only points if present
        for cls_name, color in [("Amp-only", "#005587"), ("Ctx-only", "#A84300")]:
            sub = comp_df[comp_df["rescue_class"] == cls_name]
            if not sub.empty:
                sort_col = (
                    "exp_epi_shift_ctx_minus_amp" if cls_name == "Ctx-only" else "exp_epi_shift_ctx_minus_amp"
                )
                top = sub.sort_values(sort_col, ascending=(cls_name == "Amp-only")).iloc[0]
                ax.annotate(
                    top["rescue_mut"],
                    xy=(top[x_col], top[y_col]),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color=color,
                )

        lo = min(comp_df[x_col].min(), comp_df[y_col].min()) - 0.25
        hi = max(comp_df[x_col].max(), comp_df[y_col].max()) + 0.25
        ax.plot([lo, hi], [lo, hi], "--", color="#555555", lw=1.0)
        ax.axhline(0.0, color="#999999", lw=0.6, ls=":")
        ax.axvline(0.0, color="#999999", lw=0.6, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"Ampicillin $\Delta_{\mathrm{epi}}$")
        ax.set_ylabel(r"Cefotaxime $\Delta_{\mathrm{epi}}$")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(fontsize=7.8, loc="lower right")
    fig.tight_layout()
    return fig


@st.fragment
def render_candidates_and_viewer(
    *,
    dataset_key: str,
    model_key: str,
    pos_a: int,
    wt_a: str,
    mut_a: str,
    mut_a_label: str,
    top_df: pd.DataFrame,
    top_k: int,
) -> None:
    """Interactive ranked table and persistent multi-residue 3D viewer isolated in a fragment."""
    ctx_key = (dataset_key, model_key, int(pos_a), str(mut_a), int(top_k))
    st.session_state.setdefault("recenter_seq", 0)
    st.session_state.setdefault("focused_cand_idx", 0)
    st.session_state.setdefault("focus_cand_select", 0)
    st.session_state.setdefault("prev_table_rows", [])

    if st.session_state.get("viewer_ctx_key") != ctx_key:
        st.session_state["viewer_ctx_key"] = ctx_key
        st.session_state["focused_cand_idx"] = 0
        st.session_state["focus_cand_select"] = 0
        st.session_state["prev_table_rows"] = []

    pos_b_to_best_idx: Dict[int, int] = {}
    for row_idx, row in top_df.iterrows():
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

    col_table, col_3d = st.columns([1.25, 1.0])

    with col_table:
        st.subheader(f"Top-{top_k} predicted 2nd-shell rescue candidates for {mut_a_label}")
        st.caption(
            "Select any row to focus its residue and Cβ–Cβ distance in 3D without reloading the structure."
        )
        display_df = top_df[
            [
                "rank",
                "rescue_mut",
                "pred_delta_epi",
                "pred_y_ab",
                "y_add",
                "cb_dist_A",
                "dist_site_b_A",
                "exp_delta_epi",
                "exp_y_ab",
                "exp_is_rescue",
            ]
        ].rename(
            columns={
                "rank": "Rank",
                "rescue_mut": "2nd-Shell Mut",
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
        display_df["True Rescue"] = display_df["True Rescue"].map({1: "YES", 0: "no"})
        table_event = st.dataframe(
            display_df,
            key="candidate_table",
            on_select="rerun",
            selection_mode="single-row",
            width="stretch",
            hide_index=True,
            alt=(
                f"Ranked top {top_k} predicted second-shell rescue candidates for "
                f"{mut_a_label} in {DATASET_DISPLAY[dataset_key]}"
            ),
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", format="%d"),
                "Pred Δ_epi": st.column_config.NumberColumn("Pred Δ_epi", format="%+.3f"),
                "Pred ŷ_AB": st.column_config.NumberColumn("Pred ŷ_AB", format="%+.3f"),
                "Additive y": st.column_config.NumberColumn("Additive y", format="%+.3f"),
                "Cβ–Cβ (Å)": st.column_config.NumberColumn("Cβ–Cβ (Å)", format="%.2f"),
                "Site Dist (Å)": st.column_config.NumberColumn("Site Dist (Å)", format="%.2f"),
                "Exp Δ_epi": st.column_config.NumberColumn("Exp Δ_epi", format="%+.3f"),
                "Exp y_AB": st.column_config.NumberColumn("Exp y_AB", format="%+.3f"),
            },
        )

        selected_rows = list(table_event.selection.rows)
        prev_rows = st.session_state.get("prev_table_rows", [])
        if selected_rows != prev_rows:
            st.session_state["prev_table_rows"] = selected_rows
            if selected_rows:
                sel_idx = max(0, min(int(selected_rows[0]), len(top_df) - 1))
                st.session_state["focused_cand_idx"] = sel_idx
                st.session_state["focus_cand_select"] = sel_idx

    with col_3d:
        st.subheader("3D wild-type structure viewer")
        ctrl_select, ctrl_recenter = st.columns([3.2, 1.0], vertical_alignment="bottom")
        with ctrl_select:
            # Clamp selectbox state before widget instantiation
            cur_sel = max(0, min(int(st.session_state["focus_cand_select"]), len(top_df) - 1))
            if st.session_state["focus_cand_select"] != cur_sel:
                st.session_state["focus_cand_select"] = cur_sel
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
        with ctrl_recenter:
            if st.button(
                "Recenter",
                key="recenter_view_btn",
                icon=":material/center_focus_strong:",
                width="stretch",
                help="Smoothly recenter the 3D camera on the active mutation pair",
            ):
                st.session_state["recenter_seq"] = int(st.session_state["recenter_seq"]) + 1

        show_all_labels = st.toggle(
            "Show labels for all Top-K 2nd-shell sites",
            value=True,
            key="show_all_labels",
        )

        focused_idx = max(0, min(int(st.session_state["focused_cand_idx"]), len(top_df) - 1))
        insp = top_df.iloc[focused_idx]
        protein = DATASET_TO_PROTEIN[dataset_key]
        meta = load_protein_meta()[protein]
        pdb_path = get_viewer_pdb_path(dataset_key)
        lig_cfg = CTXM14_LIGAND_VIEWER_CFG.get(dataset_key)

        payload = build_viewer_payload(
            dataset_key=dataset_key,
            top_df=top_df,
            focused_idx=focused_idx,
            pos_a=pos_a,
            wt_a=wt_a,
            mut_a=mut_a,
            meta=meta,
            pdb_path=pdb_path,
            ligand_cfg=lig_cfg,
            show_all_labels=show_all_labels,
            recenter_seq=int(st.session_state["recenter_seq"]),
        )
        render_persistent_mol3d_viewer(
            payload,
            key="mol3d_viewer",
            on_clicked_pos_b_change=_on_3d_residue_click,
        )

        pdb_name = pdb_path.name
        n_unique_sites = len(payload["second_shell_sites"])
        context_note = {
            "ctxm14_amp": "**Cyan** ball-and-stick = bound Ampicillin (`AIX`); amber sticks = catalytic quartet (S70, K73, S130, E166).",
            "ctxm14_ctx": "**Magenta** ball-and-stick = bound Cefotaxime (`CE3`); amber sticks = catalytic quartet (S70, K73, S130, E166).",
            "trpb": "**Amber** ball-and-stick = bound PLP cofactor.",
            "gb1": "**Blue** ribbon = bound IgG-Fc partner chain (Chain A).",
        }[dataset_key]
        st.caption(
            f"PDB `{pdb_name}` | **Red** = 1st-shell `{mut_a_label}` | "
            f"**Bright green** = focused 2nd-shell `#{int(insp['rank'])} {insp['rescue_mut']}` | "
            f"**Teal/mint** = all {n_unique_sites} Top-{top_k} 2nd-shell site(s) shown simultaneously (`★` = experimental rescue) | "
            f"{context_note}"
        )


def main() -> None:
    st.set_page_config(
        page_title="First-to-Second Shell Compensatory Rescue Recommender",
        layout="wide",
    )

    st.title("First-to-second shell epistasis & compensatory rescue recommender")
    st.caption(
        "Powered by frozen ESM-2 (`esm2_t12_35M_UR50D`) delta embeddings, BioPython 3D PDB geometry, "
        "and trained PyTorch / LightGBM checkpoints (`results/checkpoints/`)."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Query configuration")
        dataset_key = st.selectbox(
            "Dataset",
            options=list(DATASET_DISPLAY.keys()),
            format_func=lambda k: DATASET_DISPLAY[k],
            index=0,
            key="dataset_select",
        )
        model_key = st.selectbox(
            "Saved checkpoint model",
            options=list(MODEL_DISPLAY.keys()),
            format_func=lambda k: MODEL_DISPLAY[k],
            index=0,
            key="model_select",
        )
        only_rescued = st.checkbox(
            "Only show 1st-shell mutants with known 2nd-shell rescues",
            value=True,
            key="only_rescued_cb",
        )

        df = load_dataset(dataset_key)
        mut_options = list_deleterious_first_shell_mutations(
            df, only_with_2nd_shell_rescues=only_rescued
        )
        if not mut_options:
            mut_options = list_deleterious_first_shell_mutations(
                df, only_with_2nd_shell_rescues=False
            )

        # Pick biologically informative default if available
        default_idx = 0
        pref = DEFAULT_MUTATION_PREFERENCE.get(dataset_key)
        if pref is not None:
            for i, opt in enumerate(mut_options):
                if (opt["pos_a"], opt["mut_a"]) == pref:
                    default_idx = i
                    break

        selected_opt = st.selectbox(
            "Deleterious 1st-shell mutation (y_A < -0.30)",
            options=mut_options,
            index=default_idx,
            key="mut_select",
            format_func=lambda r: (
                f"{r['label']}  (y_A={r['y_a']:.2f} | {r['n_2nd_rescues']} true 2nd-shell rescues)"
            ),
        )
        top_k = st.slider(
            "Top-K 2nd-shell candidates",
            min_value=5,
            max_value=20,
            value=10,
            step=1,
            key="top_k_slider",
        )

    pos_a = int(selected_opt["pos_a"])
    wt_a = str(selected_opt["wt_a"])
    mut_a = str(selected_opt["mut_a"])
    mut_a_label = str(selected_opt["label"])

    ranked = cached_rank_second_shell_rescues(dataset_key, model_key, pos_a=pos_a, mut_a=mut_a)
    if ranked.empty:
        st.warning(f"No 2nd-shell partner candidates found for {mut_a_label} in {dataset_key}.")
        return

    top_df = ranked.head(top_k).copy()
    n_true_total = int(ranked["exp_is_rescue"].sum())
    n_true_in_k = int(top_df["exp_is_rescue"].sum())
    top1 = top_df.iloc[0]

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("1st-shell mutant", mut_a_label, f"y_A = {float(top1['y_a']):.2f} (log10)")
    c2.metric("1st-shell dist. to active site / Fc", f"{float(top1['dist_site_a_A']):.2f} Å", "1st shell (<5 Å)")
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

    st.divider()

    # Main 2-column interactive section isolated in @st.fragment
    render_candidates_and_viewer(
        dataset_key=dataset_key,
        model_key=model_key,
        pos_a=pos_a,
        wt_a=wt_a,
        mut_a=mut_a,
        mut_a_label=mut_a_label,
        top_df=top_df,
        top_k=top_k,
    )

    # CTX-M-14 Side-by-Side Substrate Comparison (Ampicillin vs. Cefotaxime)
    if DATASET_TO_PROTEIN[dataset_key] == "ctxm14":
        st.divider()
        st.subheader(f"CTX-M-14 substrate shift comparison: Ampicillin vs. Cefotaxime ({mut_a_label})")
        comp_df = cached_ctxm14_substrate_comparison(pos_a, mut_a, model_key)
        if not comp_df.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric("Amp-only rescues", int((comp_df["rescue_class"] == "Amp-only").sum()))
            m2.metric("Ctx-only rescues", int((comp_df["rescue_class"] == "Ctx-only").sum()))
            m3.metric("Shared (Amp + Ctx) rescues", int((comp_df["rescue_class"] == "Shared (Amp + Ctx)").sum()))

            fig_shift = plot_substrate_shift_chart(comp_df, mut_a_label)
            st.pyplot(
                fig_shift,
                width="stretch",
                alt=(
                    f"Side-by-side scatter plots comparing Ampicillin versus Cefotaxime predicted and "
                    f"experimental pairwise epistasis for {mut_a_label}"
                ),
            )
            plt.close(fig_shift)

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
                alt=(
                    f"Comparison of Ampicillin and Cefotaxime second-shell rescue ranks and epistasis "
                    f"shifts for {mut_a_label}"
                ),
                column_config={
                    "Amp Rank": st.column_config.NumberColumn("Amp Rank", format="%d"),
                    "Pred Δ_epi (Amp)": st.column_config.NumberColumn("Pred Δ_epi (Amp)", format="%+.3f"),
                    "Exp Δ_epi (Amp)": st.column_config.NumberColumn("Exp Δ_epi (Amp)", format="%+.3f"),
                    "Ctx Rank": st.column_config.NumberColumn("Ctx Rank", format="%d"),
                    "Pred Δ_epi (Ctx)": st.column_config.NumberColumn("Pred Δ_epi (Ctx)", format="%+.3f"),
                    "Exp Δ_epi (Ctx)": st.column_config.NumberColumn("Exp Δ_epi (Ctx)", format="%+.3f"),
                    "Pred Shift (Ctx - Amp)": st.column_config.NumberColumn(
                        "Pred Shift (Ctx - Amp)", format="%+.3f"
                    ),
                },
            )


if __name__ == "__main__":
    main()
