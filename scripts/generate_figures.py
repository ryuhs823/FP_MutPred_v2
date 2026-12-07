#!/usr/bin/env python3
"""Step 6 CLI: Export final results tables and generate publication-ready figures.

Exports to results/tables/:
  - benchmark_metrics.csv
  - ablation_metrics.csv
  - lopo_metrics.csv

Exports to results/figures/ (300 DPI PNG + vector SVG):
  1. fig1_model_comparison.{png,svg}
  2. fig2_ablation_3d_geometry.{png,svg}
  3. fig3_topk_rescue_curves.{png,svg}
  4. fig4_ctxm14_substrate_shift.{png,svg}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Publication styling (clean sans-serif, colorblind-safe Okabe-Ito palette)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

MODEL_ORDER = [
    "additive",
    "zero_shot_esm2",
    "lightgbm",
    "pytorch_seq_only",
    "pytorch_seq_plus_3d",
]
MODEL_LABELS = {
    "additive": "Additive",
    "zero_shot_esm2": "Zero-Shot ESM-2",
    "lightgbm": "LightGBM",
    "pytorch_seq_only": "PyTorch (Seq-Only)",
    "pytorch_seq_plus_3d": "PyTorch (Seq + 3D)",
}
MODEL_COLORS = {
    "additive": "#7F8C8D",
    "zero_shot_esm2": "#E69F00",
    "lightgbm": "#56B4E9",
    "pytorch_seq_only": "#CC79A7",
    "pytorch_seq_plus_3d": "#0072B2",
}
DATASET_LABELS = {
    "ctxm14_amp": "CTX-M-14 (Amp)",
    "ctxm14_ctx": "CTX-M-14 (Ctx)",
    "trpb": "TrpB (Tm9D8*)",
    "gb1": "GB1 (IgG-Fc)",
    "kras_raf1": "KRAS (RAF1)",
}
SPLIT_LABELS = {
    "random": "Random (80/10/10)",
    "held_out_pairs": "Held-Out Pairs",
    "held_out_rescue": "Held-Out Rescue",
    "lopo": "LOPO (Cross-Protein)",
}


def export_results_tables(
    benchmark_csv: Path,
    ablation_1st2nd_csv: Path,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build and export benchmark_metrics.csv, ablation_metrics.csv, and lopo_metrics.csv."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(benchmark_csv)
    ab12 = pd.read_csv(ablation_1st2nd_csv)

    # 1. benchmark_metrics.csv
    bench.to_csv(tables_dir / "benchmark_metrics.csv", index=False)

    # 2. lopo_metrics.csv
    lopo_df = bench[bench["split"] == "lopo"].reset_index(drop=True)
    lopo_df.to_csv(tables_dir / "lopo_metrics.csv", index=False)

    # 3. ablation_metrics.csv (seq_only vs seq_plus_3d on both full test and 1st-2nd subset)
    ab_rows = []
    for scope, src_df in [("all_pairs", bench), ("unseen_1st_2nd", ab12)]:
        sub = src_df[src_df["model"].isin(["pytorch_seq_only", "pytorch_seq_plus_3d"])]
        for (ds, sp), grp in sub.groupby(["dataset", "split"], sort=False):
            m_seq = grp[grp["model"] == "pytorch_seq_only"]
            m_3d = grp[grp["model"] == "pytorch_seq_plus_3d"]
            if m_seq.empty or m_3d.empty:
                continue
            r_s, r_3 = m_seq.iloc[0], m_3d.iloc[0]
            ab_rows.append(
                {
                    "scope": scope,
                    "dataset": ds,
                    "split": sp,
                    "n_test": int(r_3["n_test"]),
                    "n_rescues": int(r_3["n_rescues"]),
                    "seq_only_rho_y_ab": float(r_s["spearman_y_ab"]),
                    "seq_plus_3d_rho_y_ab": float(r_3["spearman_y_ab"]),
                    "delta_rho_y_ab": float(r_3["spearman_y_ab"] - r_s["spearman_y_ab"]),
                    "seq_only_rho_epi": float(r_s["spearman_delta_epi"]),
                    "seq_plus_3d_rho_epi": float(r_3["spearman_delta_epi"]),
                    "delta_rho_epi": float(r_3["spearman_delta_epi"] - r_s["spearman_delta_epi"]),
                    "seq_only_rmse": float(r_s["rmse_delta_epi"]),
                    "seq_plus_3d_rmse": float(r_3["rmse_delta_epi"]),
                    "delta_rmse": float(r_3["rmse_delta_epi"] - r_s["rmse_delta_epi"]),
                    "seq_only_auprc": float(r_s["auprc"]),
                    "seq_plus_3d_auprc": float(r_3["auprc"]),
                    "delta_auprc": float(r_3["auprc"] - r_s["auprc"]),
                    "seq_only_top5": float(r_s["top5_hit_rate"]),
                    "seq_plus_3d_top5": float(r_3["top5_hit_rate"]),
                }
            )
    ablation_df = pd.DataFrame(ab_rows)
    ablation_df.to_csv(tables_dir / "ablation_metrics.csv", index=False)
    return bench, ablation_df, lopo_df


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_model_comparison(bench: pd.DataFrame, figures_dir: Path) -> None:
    """Figure 1: Model comparison across all four splits (Spearman rho on delta_epi & y_ab)."""
    splits = ["random", "held_out_pairs", "held_out_rescue", "lopo"]
    datasets_by_split = {
        "random": ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"],
        "held_out_pairs": ["ctxm14_amp", "ctxm14_ctx", "gb1", "kras_raf1"],
        "held_out_rescue": ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"],
        "lopo": ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"],
    }

    fig, axes = plt.subplots(2, 4, figsize=(18.0, 7.8), sharey=False)
    epi_models = ["lightgbm", "pytorch_seq_only", "pytorch_seq_plus_3d"]

    for col_idx, sp in enumerate(splits):
        ds_list = datasets_by_split[sp]
        x = np.arange(len(ds_list))
        sub = bench[bench["split"] == sp]

        # Row 0: Spearman rho on delta_epi (supervised models; Additive/ESM2 = 0 baseline line)
        ax_top = axes[0, col_idx]
        width = 0.27
        for m_i, m in enumerate(epi_models):
            vals = [
                float(sub[(sub["dataset"] == ds) & (sub["model"] == m)]["spearman_delta_epi"].iloc[0])
                for ds in ds_list
            ]
            offset = (m_i - 1) * width
            bars = ax_top.bar(
                x + offset,
                vals,
                width=width * 0.88,
                color=MODEL_COLORS[m],
                label=MODEL_LABELS[m] if col_idx == 0 else None,
                edgecolor="white",
                linewidth=0.6,
            )
            for b, v in zip(bars, vals):
                va = "bottom" if v >= 0 else "top"
                dy = 0.016 if v >= 0 else -0.016
                ax_top.text(
                    b.get_x() + b.get_width() / 2,
                    v + dy,
                    f"{v:.2f}",
                    ha="center",
                    va=va,
                    fontsize=6.4,
                    color="#222222",
                )

        ax_top.axhline(0.0, color="#444444", linewidth=0.9, linestyle="-")
        ax_top.set_title(SPLIT_LABELS[sp], pad=10)
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([DATASET_LABELS[d] for d in ds_list], rotation=18, ha="right", fontsize=8.8)
        ax_top.set_ylim(-0.22 if sp == "lopo" else 0.0, 0.42 if sp == "lopo" else 1.08)
        if col_idx == 0:
            ax_top.set_ylabel(r"Epistasis Spearman $\rho(\Delta_{\mathrm{epi}})$")

        # Row 1: Spearman rho on double-mutant fitness y_ab (all 5 models)
        ax_bot = axes[1, col_idx]
        w5 = 0.16
        for m_i, m in enumerate(MODEL_ORDER):
            vals = [
                float(sub[(sub["dataset"] == ds) & (sub["model"] == m)]["spearman_y_ab"].iloc[0])
                for ds in ds_list
            ]
            offset = (m_i - 2) * w5
            ax_bot.bar(
                x + offset,
                vals,
                width=w5 * 0.92,
                color=MODEL_COLORS[m],
                label=MODEL_LABELS[m] if col_idx == 0 else None,
                edgecolor="white",
                linewidth=0.5,
            )
        ax_bot.axhline(0.0, color="#444444", linewidth=0.8)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([DATASET_LABELS[d] for d in ds_list], rotation=18, ha="right", fontsize=8.8)
        ax_bot.set_ylim(-0.08, 1.06)
        if col_idx == 0:
            ax_bot.set_ylabel(r"Double-Mutant Fitness Spearman $\rho(y_{AB})$")

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        fontsize=9.8,
        frameon=True,
    )
    fig.suptitle(
        "Model Performance Across Generalization Regimes (Random, Unseen Pairs, Unseen Rescues, Cross-Protein LOPO)",
        y=1.065,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figures_dir, "fig1_model_comparison")


def plot_fig2_ablation_3d(ablation_df: pd.DataFrame, bench: pd.DataFrame, figures_dir: Path) -> None:
    """Figure 2: Controlled 3D structural ablation (seq_only vs. seq_plus_3d)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    # Panel A: Unseen 1st-2nd shell pairs (held_out_pairs + held_out_rescue)
    ax = axes[0]
    ab_12 = ablation_df[ablation_df["scope"] == "unseen_1st_2nd"]
    panel_a_specs = [
        ("ctxm14_amp", "held_out_pairs", "CTX-M-14 Amp\n(Unseen Pairs)"),
        ("ctxm14_ctx", "held_out_pairs", "CTX-M-14 Ctx\n(Unseen Pairs)"),
        ("gb1", "held_out_pairs", "GB1\n(Unseen Pairs)"),
        ("kras_raf1", "held_out_pairs", "KRAS–RAF1\n(Unseen Pairs)"),
        ("ctxm14_amp", "held_out_rescue", "CTX-M-14 Amp\n(Unseen Rescue)"),
        ("ctxm14_ctx", "held_out_rescue", "CTX-M-14 Ctx\n(Unseen Rescue)"),
        ("trpb", "held_out_rescue", "TrpB\n(Unseen Rescue)"),
        ("gb1", "held_out_rescue", "GB1\n(Unseen Rescue)"),
        ("kras_raf1", "held_out_rescue", "KRAS–RAF1\n(Unseen Rescue)"),
    ]
    y_pos = np.arange(len(panel_a_specs))
    seq_vals, d3_vals, tick_labels = [], [], []
    for ds, sp, lbl in panel_a_specs:
        row = ab_12[(ab_12["dataset"] == ds) & (ab_12["split"] == sp)].iloc[0]
        seq_vals.append(float(row["seq_only_rho_epi"]))
        d3_vals.append(float(row["seq_plus_3d_rho_epi"]))
        tick_labels.append(lbl)

    h = 0.36
    ax.barh(y_pos + h / 2, seq_vals, height=h, color=MODEL_COLORS["pytorch_seq_only"], label="PyTorch (Seq-Only)")
    ax.barh(y_pos - h / 2, d3_vals, height=h, color=MODEL_COLORS["pytorch_seq_plus_3d"], label="PyTorch (Seq + 3D)")
    for i, (vs, v3) in enumerate(zip(seq_vals, d3_vals)):
        diff = v3 - vs
        sign = "+" if diff >= 0 else ""
        color = "#0072B2" if diff >= 0 else "#994455"
        ax.text(max(vs, v3) + 0.015, i, f"{sign}{diff:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=color)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tick_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel(r"Spearman $\rho(\Delta_{\mathrm{epi}})$ on Unseen 1st–2nd Pairs")
    ax.set_title("A. Unseen 1st–2nd Shell Pairs")

    # Panel B: Zero-Shot Cross-Protein Transfer (LOPO) all pairs
    ax = axes[1]
    ab_lopo = ablation_df[(ablation_df["scope"] == "all_pairs") & (ablation_df["split"] == "lopo")]
    lopo_ds = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
    x = np.arange(len(lopo_ds))
    w = 0.34
    s_lopo = [float(ab_lopo[ab_lopo["dataset"] == d]["seq_only_rho_epi"].iloc[0]) for d in lopo_ds]
    d_lopo = [float(ab_lopo[ab_lopo["dataset"] == d]["seq_plus_3d_rho_epi"].iloc[0]) for d in lopo_ds]
    b1 = ax.bar(x - w / 2, s_lopo, width=w, color=MODEL_COLORS["pytorch_seq_only"], label="PyTorch (Seq-Only)")
    b2 = ax.bar(x + w / 2, d_lopo, width=w, color=MODEL_COLORS["pytorch_seq_plus_3d"], label="PyTorch (Seq + 3D)")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    for bar, v in zip(list(b1) + list(b2), s_lopo + d_lopo):
        va = "bottom" if v >= 0 else "top"
        dy = 0.008 if v >= 0 else -0.008
        ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.2f}", ha="center", va=va, fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[d] for d in lopo_ds], rotation=15, ha="right", fontsize=8.8)
    ax.set_ylim(-0.17, 0.29)
    ax.set_ylabel(r"Zero-Shot LOPO Spearman $\rho(\Delta_{\mathrm{epi}})$")
    ax.set_title("B. Cross-Protein Transfer (LOPO)")

    # Panel C: RMSE Reduction from adding 3D Structure across Unseen Pairs & LOPO
    ax = axes[2]
    ab_all = ablation_df[ablation_df["scope"] == "all_pairs"]
    rmse_specs = [
        ("ctxm14_amp", "held_out_pairs", "CTX-M-14 Amp\n(Unseen Pairs)"),
        ("ctxm14_ctx", "held_out_pairs", "CTX-M-14 Ctx\n(Unseen Pairs)"),
        ("gb1", "held_out_pairs", "GB1\n(Unseen Pairs)"),
        ("kras_raf1", "held_out_pairs", "KRAS–RAF1\n(Unseen Pairs)"),
        ("ctxm14_amp", "lopo", "CTX-M-14 Amp\n(LOPO)"),
        ("ctxm14_ctx", "lopo", "CTX-M-14 Ctx\n(LOPO)"),
        ("trpb", "lopo", "TrpB\n(LOPO)"),
        ("gb1", "lopo", "GB1\n(LOPO)"),
        ("kras_raf1", "lopo", "KRAS–RAF1\n(LOPO)"),
    ]
    y_r = np.arange(len(rmse_specs))
    delta_rmses = []
    r_labels = []
    for ds, sp, lbl in rmse_specs:
        row = ab_all[(ab_all["dataset"] == ds) & (ab_all["split"] == sp)].iloc[0]
        # Positive bar = RMSE reduction (seq_only_rmse - seq_plus_3d_rmse)
        delta_rmses.append(float(row["seq_only_rmse"] - row["seq_plus_3d_rmse"]))
        r_labels.append(lbl)

    colors_r = ["#009E73" if v >= 0 else "#D55E00" for v in delta_rmses]
    ax.barh(y_r, delta_rmses, height=0.58, color=colors_r, edgecolor="white")
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    for i, v in enumerate(delta_rmses):
        ax.text(v + 0.004, i, f"-{v:.3f}" if v >= 0 else f"+{-v:.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax.set_yticks(y_r)
    ax.set_yticklabels(r_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.01, max(delta_rmses) * 1.28)
    ax.set_xlabel(r"RMSE Reduction ($\mathrm{RMSE}_{\mathrm{Seq}} - \mathrm{RMSE}_{\mathrm{Seq+3D}}$)")
    ax.set_title("C. Error Reduction from 3D Structure")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=10)
    fig.suptitle(
        "Controlled 3D Structural Geometry Ablation: Sequence-Only vs. Sequence + 3D Geometry",
        y=1.09,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figures_dir, "fig2_ablation_3d_geometry")


def plot_fig3_topk_curves(topk_csv: Path, figures_dir: Path) -> None:
    """Figure 3: Top-K compensatory rescue hit-rate curves (K=1..20) on held_out_rescue."""
    tk = pd.read_csv(topk_csv)
    tk_hr = tk[tk["split"] == "held_out_rescue"]

    datasets = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
    line_styles = {
        "additive": (":", "s", 1.8),
        "zero_shot_esm2": ("--", "^", 1.8),
        "lightgbm": ("-.", "D", 2.0),
        "pytorch_seq_only": ("--", "v", 2.0),
        "pytorch_seq_plus_3d": ("-", "o", 2.6),
    }

    fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.3), sharey=True)
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = tk_hr[tk_hr["dataset"] == ds]
        for m in MODEL_ORDER:
            msub = sub[sub["model"] == m].sort_values("k")
            ls, mk, lw = line_styles[m]
            ax.plot(
                msub["k"],
                msub["hit_rate"],
                linestyle=ls,
                marker=mk,
                markersize=4.5,
                markevery=2,
                linewidth=lw,
                color=MODEL_COLORS[m],
                label=MODEL_LABELS[m] if idx == 0 else None,
                alpha=0.95 if m == "pytorch_seq_plus_3d" else 0.85,
                zorder=5 if m == "pytorch_seq_plus_3d" else 3,
            )

        ax.axvline(5, color="#888888", linestyle=":", linewidth=1.0)
        ax.axvline(10, color="#888888", linestyle=":", linewidth=1.0)
        ax.text(5.2, 0.04, "K=5", fontsize=8, color="#555555")
        ax.text(10.2, 0.04, "K=10", fontsize=8, color="#555555")

        ax.set_title(DATASET_LABELS[ds], pad=8)
        ax.set_xlabel("Top-K Candidate Partners Ranked")
        ax.set_xlim(1, 20)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(-0.03, 1.06)
        if idx == 0:
            ax.set_ylabel("Compensatory Rescue Hit Rate@K")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=5, fontsize=9.6)
    fig.suptitle(
        "Top-K Compensatory Rescue Hit-Rate Curves on Unseen Deleterious 1st-Shell Mutations (held_out_rescue)",
        y=1.11,
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, figures_dir, "fig3_topk_rescue_curves")


def plot_fig4_ctxm14_substrate_shift(processed_dir: Path, figures_dir: Path) -> dict:
    """Figure 4: CTX-M-14 substrate shift (Ampicillin vs. Cefotaxime delta_epi)."""
    amp = pd.read_csv(processed_dir / "ctxm14_amp.csv")
    ctx = pd.read_csv(processed_dir / "ctxm14_ctx.csv")

    merged = amp.merge(
        ctx,
        on=["pos_a", "pos_b", "wt_a", "wt_b", "mut_a", "mut_b", "shell_a", "shell_b", "shell_pair"],
        suffixes=("_amp", "_ctx"),
    )
    x = merged["delta_epi_amp"].to_numpy()
    y = merged["delta_epi_ctx"].to_numpy()
    r_val, _ = pearsonr(x, y)
    rho_val, _ = spearmanr(x, y)

    both_res = (merged["is_rescue_amp"] == 1) & (merged["is_rescue_ctx"] == 1)
    amp_only = (merged["is_rescue_amp"] == 1) & (merged["is_rescue_ctx"] == 0)
    ctx_only = (merged["is_rescue_amp"] == 0) & (merged["is_rescue_ctx"] == 1)
    neither = ~(both_res | amp_only | ctx_only)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Scatter of delta_epi (Amp vs Ctx) highlighting substrate-specific rescues
    ax = axes[0]
    ax.scatter(
        merged.loc[neither, "delta_epi_amp"],
        merged.loc[neither, "delta_epi_ctx"],
        s=5,
        alpha=0.14,
        color="#B0BEC5",
        edgecolors="none",
        rasterized=True,
        label=f"Non-rescue pairs (n={int(neither.sum()):,})",
    )
    ax.scatter(
        merged.loc[amp_only, "delta_epi_amp"],
        merged.loc[amp_only, "delta_epi_ctx"],
        s=32,
        alpha=0.88,
        color="#0072B2",
        edgecolors="white",
        linewidth=0.4,
        label=f"Amp-only rescue (n={int(amp_only.sum())})",
        zorder=4,
    )
    ax.scatter(
        merged.loc[ctx_only, "delta_epi_amp"],
        merged.loc[ctx_only, "delta_epi_ctx"],
        s=36,
        alpha=0.92,
        color="#D55E00",
        marker="^",
        edgecolors="white",
        linewidth=0.4,
        label=f"Ctx-only rescue (n={int(ctx_only.sum())})",
        zorder=5,
    )
    ax.scatter(
        merged.loc[both_res, "delta_epi_amp"],
        merged.loc[both_res, "delta_epi_ctx"],
        s=44,
        alpha=0.95,
        color="#009E73",
        marker="D",
        edgecolors="black",
        linewidth=0.5,
        label=f"Shared Amp + Ctx rescue (n={int(both_res.sum())})",
        zorder=6,
    )

    lim_lo = min(x.min(), y.min()) - 0.3
    lim_hi = max(x.max(), y.max()) + 0.3
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#444444", linestyle="--", linewidth=1.0, zorder=2)
    ax.axhline(0.0, color="#888888", linewidth=0.6, linestyle=":")
    ax.axvline(0.0, color="#888888", linewidth=0.6, linestyle=":")

    # Annotate top Amp-biased Amp-only rescue and top Ctx-biased Ctx-only 1st-2nd rescue
    cand_amp = merged.loc[amp_only & (merged["shell_pair"] == "1st-2nd")].copy()
    if not cand_amp.empty:
        cand_amp["amp_adv"] = cand_amp["delta_epi_amp"] - cand_amp["delta_epi_ctx"]
        top_a = cand_amp.sort_values("amp_adv", ascending=False).iloc[0]
        lbl_a = f"{top_a['wt_a']}{top_a['pos_a']}{top_a['mut_a']} + {top_a['wt_b']}{top_a['pos_b']}{top_a['mut_b']}"
        ax.annotate(
            lbl_a,
            xy=(top_a["delta_epi_amp"], top_a["delta_epi_ctx"]),
            xytext=(top_a["delta_epi_amp"] + 1.0, top_a["delta_epi_ctx"] - 1.35),
            fontsize=8.3,
            fontweight="bold",
            color="#005587",
            arrowprops=dict(arrowstyle="->", color="#005587", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#005587", alpha=0.95),
            zorder=7,
        )

    cand_ctx = merged.loc[ctx_only & (merged["shell_pair"] == "1st-2nd")].copy()
    if not cand_ctx.empty:
        cand_ctx["ctx_adv"] = cand_ctx["delta_epi_ctx"] - cand_ctx["delta_epi_amp"]
        top_c = cand_ctx.sort_values("ctx_adv", ascending=False).iloc[0]
        lbl_c = f"{top_c['wt_a']}{top_c['pos_a']}{top_c['mut_a']} + {top_c['wt_b']}{top_c['pos_b']}{top_c['mut_b']}"
        ax.annotate(
            lbl_c,
            xy=(top_c["delta_epi_amp"], top_c["delta_epi_ctx"]),
            xytext=(top_c["delta_epi_amp"] - 2.35, top_c["delta_epi_ctx"] + 0.85),
            fontsize=8.3,
            fontweight="bold",
            color="#A84300",
            arrowprops=dict(arrowstyle="->", color="#A84300", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#A84300", alpha=0.95),
            zorder=7,
        )

    ax.text(
        0.03,
        0.96,
        f"Matched pairs: n = {len(merged):,}\nPearson r = {r_val:.3f}\nSpearman ρ = {rho_val:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CCCCCC", alpha=0.94),
    )
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel(r"Ampicillin Epistasis $\Delta_{\mathrm{epi}}^{\mathrm{Amp}}$ ($\log_{10}$ fitness)")
    ax.set_ylabel(r"Cefotaxime Epistasis $\Delta_{\mathrm{epi}}^{\mathrm{Ctx}}$ ($\log_{10}$ fitness)")
    ax.set_title("A. Pairwise Epistasis Across Substrates (Amp vs. Ctx)")
    ax.legend(loc="lower right", fontsize=8.4)

    # Panel B: Absolute epistasis shift |delta_epi_ctx - delta_epi_amp| by shell_pair
    ax2 = axes[1]
    merged["abs_shift"] = (merged["delta_epi_ctx"] - merged["delta_epi_amp"]).abs()
    shell_order = ["1st-1st", "1st-2nd", "1st-distal", "2nd-2nd", "2nd-distal", "distal-distal"]
    present_shells = [sp for sp in shell_order if (merged["shell_pair"] == sp).any()]
    data_by_shell = [merged.loc[merged["shell_pair"] == sp, "abs_shift"].to_numpy() for sp in present_shells]

    bp = ax2.boxplot(
        data_by_shell,
        positions=np.arange(len(present_shells)),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.6),
    )
    box_colors = ["#0072B2", "#009E73", "#56B4E9", "#CC79A7", "#E69F00", "#999999"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    whisker_tops = [float(cap.get_ydata()[0]) for cap in bp["caps"][1::2]]
    for i, (vals, w_top) in enumerate(zip(data_by_shell, whisker_tops)):
        med = float(np.median(vals))
        ax2.text(
            i,
            w_top + 0.08,
            f"med={med:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )

    ax2.set_xticks(np.arange(len(present_shells)))
    ax2.set_xticklabels(present_shells, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel(r"Absolute Epistasis Shift $|\Delta_{\mathrm{epi}}^{\mathrm{Ctx}} - \Delta_{\mathrm{epi}}^{\mathrm{Amp}}|$")
    ax2.set_title("B. Substrate Epistasis Rewiring by Shell Pair")
    ax2.set_ylim(-0.08, max(whisker_tops) + 0.45)

    fig.suptitle(
        "CTX-M-14 β-Lactamase Substrate Shift: Ampicillin vs. Cefotaxime Epistasis & Rescue Specificity",
        y=1.02,
        fontsize=12.8,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, figures_dir, "fig4_ctxm14_substrate_shift")

    return {
        "n_matched": int(len(merged)),
        "pearson_r": float(r_val),
        "spearman_rho": float(rho_val),
        "shared_rescues": int(both_res.sum()),
        "amp_only_rescues": int(amp_only.sum()),
        "ctx_only_rescues": int(ctx_only.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 6 tables and publication figures.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--benchmark-csv", type=Path, default=Path("results/benchmark_summary.csv"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    bench, ablation_df, lopo_df = export_results_tables(
        benchmark_csv=args.benchmark_csv,
        ablation_1st2nd_csv=args.tables_dir / "ablation_1st2nd.csv",
        tables_dir=args.tables_dir,
    )
    plot_fig1_model_comparison(bench, args.figures_dir)
    plot_fig2_ablation_3d(ablation_df, bench, args.figures_dir)
    plot_fig3_topk_curves(args.tables_dir / "topk_curves.csv", args.figures_dir)
    shift_stats = plot_fig4_ctxm14_substrate_shift(args.processed_dir, args.figures_dir)

    print("Exported tables:")
    for fn in ["benchmark_metrics.csv", "ablation_metrics.csv", "lopo_metrics.csv"]:
        p = args.tables_dir / fn
        print(f"  {p} ({len(pd.read_csv(p))} rows)")
    print("\nGenerated figures:")
    for fn in sorted(args.figures_dir.iterdir()):
        print(f"  {fn} ({fn.stat().st_size:,} bytes)")
    print("\nCTX-M-14 Substrate Shift Stats:", shift_stats)


if __name__ == "__main__":
    main()
