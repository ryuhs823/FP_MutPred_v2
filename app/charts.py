"""Interactive Apache ECharts builders for FP_MutPred v2.

All charts use Arrow-backed DataFrames in ``dataset.source`` with JSON-safe
options (no JavaScript callbacks) so they automatically follow the active
Streamlit light/dark theme and support hover tooltips and click selection.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

SUBSTRATE_CLASSES: List[Tuple[str, str, str, int]] = [
    ("Non-rescue", "#94A3B8", "circle", 8),
    ("Amp-only", "#29B6F6", "circle", 12),
    ("Ctx-only", "#FF7043", "triangle", 13),
    ("Shared (Amp + Ctx)", "#00C853", "diamond", 14),
]

MODEL_LABELS: Dict[str, str] = {
    "additive": "Additive",
    "zero_shot_esm2": "Zero-Shot ESM-2",
    "lightgbm": "LightGBM",
    "pytorch_seq_only": "PyTorch (Seq-only)",
    "pytorch_seq_plus_3d": "PyTorch (ESM-2 + 3D)",
}

SPLIT_LABELS: Dict[str, str] = {
    "random": "Random",
    "held_out_pairs": "Held-Out Pairs",
    "held_out_rescue": "Held-Out Rescue",
    "lopo": "LOPO (Zero-Shot)",
}


def build_ctxm14_substrate_echarts(
    comp_df: pd.DataFrame,
    *,
    mode: str = "predicted",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Build interactive Ampicillin vs. Cefotaxime delta_epi scatter spec with point selection."""
    if mode == "predicted":
        x_col, y_col = "pred_delta_epi_amp", "pred_delta_epi_ctx"
        x_name, y_name = "Ampicillin Pred Δ_epi", "Cefotaxime Pred Δ_epi"
    else:
        x_col, y_col = "exp_delta_epi_amp", "exp_delta_epi_ctx"
        x_name, y_name = "Ampicillin Exp Δ_epi", "Cefotaxime Exp Δ_epi"

    plot_df = comp_df[
        [
            "rescue_mut",
            "pos_b",
            "mut_b",
            "rescue_class",
            "rank_amp",
            "rank_ctx",
            "pred_delta_epi_amp",
            "pred_delta_epi_ctx",
            "exp_delta_epi_amp",
            "exp_delta_epi_ctx",
            "pred_epi_shift_ctx_minus_amp",
        ]
    ].copy()
    for col in [
        "pred_delta_epi_amp",
        "pred_delta_epi_ctx",
        "exp_delta_epi_amp",
        "exp_delta_epi_ctx",
        "pred_epi_shift_ctx_minus_amp",
    ]:
        plot_df[col] = plot_df[col].round(3)

    lo = round(float(min(plot_df[x_col].min(), plot_df[y_col].min())) - 0.25, 2)
    hi = round(float(max(plot_df[x_col].max(), plot_df[y_col].max())) + 0.25, 2)

    datasets: List[Dict[str, Any]] = [{"source": plot_df}]
    series: List[Dict[str, Any]] = []
    present_classes = set(plot_df["rescue_class"].astype(str).unique())

    for cls_name, color, symbol, size in SUBSTRATE_CLASSES:
        if cls_name not in present_classes:
            continue
        ds_idx = len(datasets)
        datasets.append(
            {
                "transform": {
                    "type": "filter",
                    "config": {"dimension": "rescue_class", "=": cls_name},
                }
            }
        )
        s_cfg: Dict[str, Any] = {
            "name": cls_name,
            "type": "scatter",
            "datasetIndex": ds_idx,
            "symbol": symbol,
            "symbolSize": size,
            "selectedMode": "single",
            "itemStyle": {
                "color": color,
                "opacity": 0.92 if cls_name != "Non-rescue" else 0.50,
            },
            "emphasis": {"scale": 1.35},
            "encode": {
                "x": x_col,
                "y": y_col,
                "itemName": "rescue_mut",
                "tooltip": ["rescue_mut", x_col, y_col, "rank_amp", "rank_ctx"],
            },
        }
        if not series:
            s_cfg["markLine"] = {
                "silent": True,
                "symbol": "none",
                "lineStyle": {"type": "dashed", "width": 1},
                "label": {"show": False},
                "data": [
                    [{"coord": [lo, lo]}, {"coord": [hi, hi]}],
                    {"xAxis": 0},
                    {"yAxis": 0},
                ],
            }
        series.append(s_cfg)

    option: Dict[str, Any] = {
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 22, "top": 38, "bottom": 46},
        "tooltip": {"trigger": "item"},
        "dataset": datasets,
        "xAxis": {
            "type": "value",
            "name": x_name,
            "nameLocation": "middle",
            "nameGap": 28,
            "min": lo,
            "max": hi,
        },
        "yAxis": {
            "type": "value",
            "name": y_name,
            "nameLocation": "middle",
            "nameGap": 38,
            "min": lo,
            "max": hi,
        },
        "series": series,
    }
    return option, plot_df


def build_position_aa_profile_option(
    ranked_df: pd.DataFrame,
    *,
    pos_b: int,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Build grouped bar ECharts option for all tested AA substitutions at a 2nd-shell position."""
    sub = ranked_df[ranked_df["pos_b"] == int(pos_b)].copy()
    sub = sub.sort_values("pred_delta_epi", ascending=False, kind="mergesort").reset_index(drop=True)
    plot_df = pd.DataFrame(
        {
            "AA": sub["mut_b"].astype(str) + sub["exp_is_rescue"].map({1: " ★", 0: ""}),
            "Mutation": sub["rescue_mut"].astype(str),
            "Pred Δ_epi": sub["pred_delta_epi"].round(3),
            "Exp Δ_epi": sub["exp_delta_epi"].round(3),
            "Pred ŷ_AB": sub["pred_y_ab"].round(3),
            "Exp y_AB": sub["exp_y_ab"].round(3),
        }
    )

    option: Dict[str, Any] = {
        "legend": {"top": 0},
        "grid": {"left": 52, "right": 16, "top": 34, "bottom": 42},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "dataset": {"source": plot_df},
        "xAxis": {
            "type": "category",
            "name": "Mutant AA (★ = true rescue)",
            "nameLocation": "middle",
            "nameGap": 26,
            "axisLabel": {"interval": 0},
        },
        "yAxis": {
            "type": "value",
            "name": "Δ_epi (log10)",
        },
        "series": [
            {
                "type": "bar",
                "name": "Pred Δ_epi",
                "encode": {"x": "AA", "y": "Pred Δ_epi"},
            },
            {
                "type": "bar",
                "name": "Exp Δ_epi",
                "encode": {"x": "AA", "y": "Exp Δ_epi"},
            },
        ],
    }
    return option, plot_df


def build_model_comparison_option(
    cmp_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Build grouped bar ECharts option comparing PyTorch, LightGBM, Additive, and Experimental y_AB."""
    plot_df = pd.DataFrame(
        {
            "Candidate": cmp_df["rescue_mut"].astype(str)
            + cmp_df["exp_is_rescue"].map({1: " ★", 0: ""}),
            "PyTorch ŷ_AB": cmp_df["pytorch_y_ab"].round(3),
            "LightGBM ŷ_AB": cmp_df["lightgbm_y_ab"].round(3),
            "Additive y": cmp_df["y_add"].round(3),
            "Exp y_AB": cmp_df["exp_y_ab"].round(3),
        }
    )

    return {
        "legend": {"top": 0},
        "grid": {"left": 52, "right": 16, "top": 38, "bottom": 52},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "dataset": {"source": plot_df},
        "xAxis": {
            "type": "category",
            "axisLabel": {"interval": 0, "rotate": 30},
        },
        "yAxis": {"type": "value", "name": "Fitness (log10 rel. WT)"},
        "series": [
            {"type": "bar", "name": "PyTorch ŷ_AB", "encode": {"x": "Candidate", "y": "PyTorch ŷ_AB"}},
            {"type": "bar", "name": "LightGBM ŷ_AB", "encode": {"x": "Candidate", "y": "LightGBM ŷ_AB"}},
            {"type": "bar", "name": "Additive y", "encode": {"x": "Candidate", "y": "Additive y"}},
            {"type": "line", "name": "Exp y_AB", "symbolSize": 8, "encode": {"x": "Candidate", "y": "Exp y_AB"}},
        ],
    }


def build_benchmark_bar_option(
    bench_df: pd.DataFrame,
    *,
    dataset_key: str,
    metric_col: str,
    metric_label: str,
) -> Dict[str, Any]:
    """Build grouped bar chart comparing all 5 models across splits for one dataset."""
    sub = bench_df[bench_df["dataset"] == dataset_key].copy()
    sub["split_label"] = sub["split"].map(SPLIT_LABELS).fillna(sub["split"])
    sub["model_label"] = sub["model"].map(MODEL_LABELS).fillna(sub["model"])

    split_order = [SPLIT_LABELS[s] for s in ["random", "held_out_pairs", "held_out_rescue", "lopo"] if s in set(sub["split"])]
    model_order = [MODEL_LABELS[m] for m in ["additive", "zero_shot_esm2", "lightgbm", "pytorch_seq_only", "pytorch_seq_plus_3d"] if m in set(sub["model"])]

    wide = (
        sub.pivot_table(index="split_label", columns="model_label", values=metric_col, aggfunc="mean")
        .reindex(index=split_order, columns=model_order)
        .round(3)
        .reset_index()
    )

    return {
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 18, "top": 42, "bottom": 38},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "dataset": {"source": wide},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": metric_label},
        "series": [
            {"type": "bar", "name": m, "encode": {"x": "split_label", "y": m}}
            for m in model_order
        ],
    }


def build_ablation_bar_option(
    ablation_df: pd.DataFrame,
    *,
    scope: str,
) -> Dict[str, Any]:
    """Build side-by-side seq_only vs seq_plus_3d Spearman rho(delta_epi) chart."""
    sub = ablation_df[ablation_df["scope"] == scope].copy()
    sub["regime"] = sub["dataset"].astype(str) + " / " + sub["split"].map(SPLIT_LABELS).fillna(sub["split"])
    plot_df = pd.DataFrame(
        {
            "Regime": sub["regime"],
            "Seq-only ρ(Δ_epi)": sub["seq_only_rho_epi"].round(3),
            "Seq + 3D ρ(Δ_epi)": sub["seq_plus_3d_rho_epi"].round(3),
            "Δρ (3D gain)": sub["delta_rho_epi"].round(3),
        }
    )
    return {
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 18, "top": 38, "bottom": 76},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 28}},
        "yAxis": {"type": "value", "name": "Spearman ρ(Δ_epi)"},
        "series": [
            {"type": "bar", "name": "Seq-only ρ(Δ_epi)", "encode": {"x": "Regime", "y": "Seq-only ρ(Δ_epi)"}},
            {"type": "bar", "name": "Seq + 3D ρ(Δ_epi)", "encode": {"x": "Regime", "y": "Seq + 3D ρ(Δ_epi)"}},
        ],
    }


def build_topk_curve_option(
    topk_df: pd.DataFrame,
    *,
    dataset_key: str,
    split_key: str,
) -> Dict[str, Any]:
    """Build interactive Top-K rescue hit-rate curve across k = 1..20."""
    sub = topk_df[(topk_df["dataset"] == dataset_key) & (topk_df["split"] == split_key)].copy()
    sub["model_label"] = sub["model"].map(MODEL_LABELS).fillna(sub["model"])
    model_order = [
        MODEL_LABELS[m]
        for m in ["additive", "zero_shot_esm2", "lightgbm", "pytorch_seq_only", "pytorch_seq_plus_3d"]
        if m in set(sub["model"])
    ]
    wide = (
        sub.pivot_table(index="k", columns="model_label", values="hit_rate", aggfunc="mean")
        .reindex(columns=model_order)
        .round(3)
        .reset_index()
    )
    return {
        "legend": {"top": 0},
        "grid": {"left": 56, "right": 18, "top": 42, "bottom": 42},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": wide},
        "xAxis": {"type": "value", "name": "Top-K", "nameLocation": "middle", "nameGap": 26, "min": 1},
        "yAxis": {"type": "value", "name": "Rescue hit rate", "min": 0, "max": 1},
        "series": [
            {
                "type": "line",
                "name": m,
                "smooth": False,
                "symbolSize": 6,
                "encode": {"x": "k", "y": m},
            }
            for m in model_order
        ],
    }
