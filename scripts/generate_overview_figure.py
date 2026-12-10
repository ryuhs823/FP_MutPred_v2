#!/usr/bin/env python3
"""Generate publication-grade high-level pipeline & architecture overview diagram (fig0).

Outputs:
    results/figures/fig0_pipeline_overview.png (300 DPI)
    results/figures/fig0_pipeline_overview.svg
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.6,
    radius: float = 0.018,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _header_band(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    text: str,
    fontsize: float = 10.5,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor=fc,
        edgecolor=fc,
        linewidth=0.5,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        color="white",
        fontsize=fontsize,
        fontweight="bold",
        family="DejaVu Sans",
        zorder=zorder + 1,
    )


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.8,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def generate_overview_figure(out_dir: Path = FIGURES_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.0, 7.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer subtle frame for clean contrast in both GitHub light & dark modes
    _box(ax, 0.008, 0.012, 0.984, 0.976, fc="#FFFFFF", ec="#CBD5E1", lw=1.2, radius=0.016, zorder=1)

    # Top Title Banner
    _box(ax, 0.022, 0.875, 0.956, 0.095, fc="#0F254A", ec="#0F254A", lw=0.8, radius=0.014, zorder=2)
    ax.text(
        0.50,
        0.935,
        "FP_MutPred — High-Level Technical Overview & Multimodal Architecture",
        ha="center",
        va="center",
        color="#FFFFFF",
        fontsize=15.5,
        fontweight="bold",
        family="DejaVu Sans",
        zorder=3,
    )
    ax.text(
        0.50,
        0.896,
        "Predicting First-to-Second Shell Pairwise Epistasis (Δ_epi) & Compensatory Rescues Across Enzymes and Binding Interfaces",
        ha="center",
        va="center",
        color="#BFDBFE",
        fontsize=10.2,
        family="DejaVu Sans",
        zorder=3,
    )

    # =========================================================================
    # STAGE 1: Multi-Protein DMS + 3D PDB Shell Annotation (Left column)
    # =========================================================================
    x1, w1 = 0.028, 0.215
    _box(ax, x1, 0.245, w1, 0.595, fc="#F8FAFC", ec="#1B365D", lw=1.6, radius=0.015)
    _header_band(ax, x1 + 0.008, 0.785, w1 - 0.016, 0.046, fc="#1B365D", text="1. DMS Data & 3D Shells", fontsize=9.8)

    # Datasets box
    _box(ax, x1 + 0.012, 0.530, w1 - 0.024, 0.238, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, radius=0.010, zorder=3)
    ax.text(x1 + 0.020, 0.749, "4 Families / 5 DMS Assays", fontsize=9.0, fontweight="bold", color="#0F254A", zorder=4)
    ax.text(
        x1 + 0.020,
        0.728,
        "• CTX-M-14 β-Lactamase\n"
        "   Amp & Ctx (1YLT) — 46.9k×2\n"
        "• TrpB Active Site (8VHH)\n"
        "   PLP cofactor — 2,166\n"
        "• GB1–IgG Fc (1FCC) — 50,000*\n"
        "• KRAS–RAF1 (6VJJ) — 20,032",
        va="top",
        fontsize=7.8,
        color="#334155",
        linespacing=1.34,
        zorder=4,
    )

    # BioPython 3D shells box
    _box(ax, x1 + 0.012, 0.262, w1 - 0.024, 0.248, fc="#EFF6FF", ec="#93C5FD", lw=1.0, radius=0.010, zorder=3)
    ax.text(x1 + 0.020, 0.492, "BioPython 3D Shell Mapping", fontsize=9.0, fontweight="bold", color="#1D4ED8", zorder=4)
    ax.text(
        x1 + 0.020,
        0.468,
        "Min heavy-atom dist. to active\nsite, cofactor, or partner:\n"
        "  ● 1st shell:   < 5.0 Å (query)\n"
        "  ● 2nd shell:  5.0 – 9.0 Å\n"
        "  ● Distal:       > 9.0 Å\n"
        "WT-referenced log fitness:\n"
        "Δ_epi = y_AB − (y_A + y_B − y_WT)",
        va="top",
        fontsize=7.6,
        color="#1E293B",
        linespacing=1.32,
        zorder=4,
    )

    # =========================================================================
    # STAGE 2: Disk-Cached Multimodal Features (Center-Left, 2 stacked cards)
    # =========================================================================
    x2, w2 = 0.275, 0.215

    # Top card: Frozen ESM-2
    _box(ax, x2, 0.560, w2, 0.280, fc="#EFF6FF", ec="#2563EB", lw=1.6, radius=0.015)
    _header_band(ax, x2 + 0.008, 0.785, w2 - 0.016, 0.046, fc="#2563EB", text="2A. Frozen ESM-2 (35M)", fontsize=9.8)
    ax.text(
        x2 + 0.018,
        0.768,
        "Extracted ONCE on WT + single\nmutants (4,138 muts; 35.3s MPS)\nand disk-cached (.pt):\n\n"
        "• Δh_A = h_A^mut − h_A^WT ∈ ℝ⁴⁸⁰\n"
        "• Δh_B = h_B^mut − h_B^WT ∈ ℝ⁴⁸⁰\n"
        "• Masked marginal LLRs (zero-shot\n"
        "   baseline & virtual y_B proxy)",
        va="top",
        fontsize=8.0,
        color="#1E293B",
        linespacing=1.30,
        zorder=4,
    )

    # Bottom card: 3D Pairwise Geometry
    _box(ax, x2, 0.245, w2, 0.285, fc="#ECFDF5", ec="#16A34A", lw=1.6, radius=0.015)
    _header_band(ax, x2 + 0.008, 0.476, w2 - 0.016, 0.046, fc="#16A34A", text="2B. 3D Pairwise Geometry", fontsize=9.8)
    ax.text(
        x2 + 0.018,
        0.458,
        "12-dim structural feature vector\ncomputed from WT crystal PDBs:\n\n"
        "• Cβ–Cβ distance (Cα for Gly)\n"
        "• Min heavy-atom pair distance\n"
        "• dist_site_a, dist_site_b (Å)\n"
        "• WT monomer SASA_a, SASA_b\n"
        "• 6 one-hot shell_pair indicators\n"
        "• (+ 9-dim biophysical deltas/prod.)",
        va="top",
        fontsize=8.0,
        color="#1E293B",
        linespacing=1.28,
        zorder=4,
    )

    # Arrows Stage 1 -> Stage 2
    _arrow(ax, (x1 + w1 + 0.004, 0.675), (x2 - 0.005, 0.700), color="#2563EB")
    _arrow(ax, (x1 + w1 + 0.004, 0.395), (x2 - 0.005, 0.388), color="#16A34A")

    # =========================================================================
    # STAGE 3: PyTorch Pairwise Interaction Network (Center-Right)
    # =========================================================================
    x3, w3 = 0.522, 0.228
    _box(ax, x3, 0.245, w3, 0.595, fc="#FAF5FF", ec="#7C3AED", lw=1.8, radius=0.015)
    _header_band(ax, x3 + 0.008, 0.785, w3 - 0.016, 0.046, fc="#7C3AED", text="3. PyTorch Interaction Net", fontsize=9.8)

    # Internal submodules
    _box(ax, x3 + 0.014, 0.658, w3 - 0.028, 0.108, fc="#FFFFFF", ec="#C4B5FD", lw=1.1, radius=0.010, zorder=3)
    ax.text(
        x3 + w3 / 2.0,
        0.712,
        "Shared Embedding Projector\nΔh_A, Δh_B → z_A, z_B ∈ ℝ⁶⁴\n(Linear + LayerNorm + GELU + Drop 0.2)",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#1E293B",
        linespacing=1.28,
        zorder=4,
    )

    _box(ax, x3 + 0.014, 0.502, w3 - 0.028, 0.125, fc="#FFFFFF", ec="#C4B5FD", lw=1.1, radius=0.010, zorder=3)
    ax.text(
        x3 + w3 / 2.0,
        0.564,
        "Pairwise Interaction + 3D FiLM\n[Bilinear(z_A, z_B), z_A⊙z_B, |z_A−z_B|]\nModulated by 3D Geometry Gate\n(Ablation: seq_only vs. seq_plus_3d)",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#1E293B",
        linespacing=1.28,
        zorder=4,
    )

    _box(ax, x3 + 0.014, 0.365, w3 - 0.028, 0.106, fc="#F3E8FF", ec="#A855F7", lw=1.1, radius=0.010, zorder=3)
    ax.text(
        x3 + w3 / 2.0,
        0.418,
        "LOPO Global-Epistasis Head\nFloor-Normalized Saturating Monotonic\nCurve + Protein-Balanced Weights",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#581C87",
        linespacing=1.28,
        zorder=4,
    )

    _box(ax, x3 + 0.014, 0.262, w3 - 0.028, 0.082, fc="#1B365D", ec="#1B365D", lw=1.0, radius=0.010, zorder=3)
    ax.text(
        x3 + w3 / 2.0,
        0.303,
        "Output: Δ̂_epi → ŷ_AB = y_add + Δ̂_epi\nAdamW • Huber Loss • Early Stop (val ρ)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#FFFFFF",
        linespacing=1.35,
        zorder=4,
    )

    # Internal downward arrows inside Stage 3
    _arrow(ax, (x3 + w3 / 2.0, 0.656), (x3 + w3 / 2.0, 0.630), color="#7C3AED", lw=1.4)
    _arrow(ax, (x3 + w3 / 2.0, 0.500), (x3 + w3 / 2.0, 0.474), color="#7C3AED", lw=1.4)
    _arrow(ax, (x3 + w3 / 2.0, 0.363), (x3 + w3 / 2.0, 0.347), color="#7C3AED", lw=1.4)

    # Arrows Stage 2 -> Stage 3
    _arrow(ax, (x2 + w2 + 0.004, 0.712), (x3 - 0.005, 0.712), color="#2563EB")
    _arrow(ax, (x2 + w2 + 0.004, 0.390), (x3 - 0.005, 0.555), color="#16A34A", rad=-0.12)

    # =========================================================================
    # STAGE 4: Zero-Leakage Eval & Interactive Virtual Screening (Right column)
    # =========================================================================
    x4, w4 = 0.782, 0.194

    # Top card: Rigorous Evaluation
    _box(ax, x4, 0.548, w4, 0.292, fc="#FFFBEB", ec="#D97706", lw=1.6, radius=0.015)
    _header_band(ax, x4 + 0.008, 0.785, w4 - 0.016, 0.046, fc="#D97706", text="4A. Zero-Leakage Eval", fontsize=9.8)
    ax.text(
        x4 + 0.014,
        0.772,
        "4 Splits (22 pytest checks):\n"
        "• random (80/10/10)\n"
        "• held_out_pairs (unseen sites)\n"
        "• held_out_rescue (unseen 1st)\n"
        "• lopo (zero-shot 4 proteins)\n"
        "Baselines: Additive, Zero-Shot\n"
        "ESM-2, LightGBM, Seq-only\n"
        "Metrics: ρ, RMSE, AUROC,\n"
        "AUPRC, Hit@5 / Hit@10",
        va="top",
        fontsize=7.5,
        color="#1E293B",
        linespacing=1.28,
        zorder=4,
    )

    # Bottom card: Streamlit v2 + Virtual Screen
    _box(ax, x4, 0.245, w4, 0.275, fc="#F0F9FF", ec="#0284C7", lw=1.6, radius=0.015)
    _header_band(ax, x4 + 0.008, 0.466, w4 - 0.016, 0.046, fc="#0284C7", text="4B. 3D Virtual Screening", fontsize=9.8)
    ax.text(
        x4 + 0.014,
        0.453,
        "Streamlit v2 + 3Dmol.js App:\n"
        "• Input: deleterious 1st-shell\n"
        "• Scans ALL PDB 2nd-shell sites\n"
        "   × 19 AAs (2,641 virtual muts)\n"
        "• Color-coded provenance:\n"
        "   ● Measured (Real DMS)\n"
        "   ● Novel pair (Real y_B)\n"
        "   ● Novel site (ESM-2 y_B)\n"
        "• Rank by ŷ_AB or pure Δ_epi",
        va="top",
        fontsize=7.4,
        color="#1E293B",
        linespacing=1.22,
        zorder=4,
    )

    # Arrows Stage 3 -> Stage 4
    _arrow(ax, (x3 + w3 + 0.004, 0.670), (x4 - 0.005, 0.690), color="#D97706")
    _arrow(ax, (x3 + w3 + 0.004, 0.315), (x4 - 0.005, 0.375), color="#0284C7")

    # =========================================================================
    # BOTTOM STRIP: Headline Quantitative Takeaways
    # =========================================================================
    _box(ax, 0.028, 0.042, 0.948, 0.168, fc="#F1F5F9", ec="#94A3B8", lw=1.2, radius=0.014)
    ax.text(
        0.044,
        0.184,
        "Key Quantitative Highlights (Real Data Only, Seed = 42)",
        fontsize=9.8,
        fontweight="bold",
        color="#0F254A",
        zorder=4,
    )

    kpis = [
        ("81.7% Hit@5 / 88.3% Hit@10", "Unseen 1st-shell rescues (100% on GB1,\nTrpB & KRAS; 75% CTX-M-14 Amp)", "#16A34A"),
        ("8 / 9 Unseen 1st–2nd Wins", "3D geometry lifts ρ(Δ_epi) up to +0.080\n& boosts held_out_rescue Hit@5 +6.8 pts", "#2563EB"),
        ("−18% to −53% LOPO RMSE", "Zero-shot cross-protein RMSE drop below\nAdditive across all 5 target datasets", "#7C3AED"),
        (">2× 2nd-Shell Substrate Shift", "CTX-M-14 Amp vs. Ctx: only 15/249 shared\n(Y105W + N106Y vs. Y105W + N106Q)", "#D97706"),
    ]
    kw = 0.220
    gap = 0.012
    for i, (val, desc, col) in enumerate(kpis):
        kx = 0.044 + i * (kw + gap)
        _box(ax, kx, 0.056, kw, 0.106, fc="#FFFFFF", ec=col, lw=1.2, radius=0.010, zorder=3)
        ax.text(kx + 0.010, 0.136, val, fontsize=9.0, fontweight="bold", color=col, zorder=4)
        ax.text(kx + 0.010, 0.110, desc, va="top", fontsize=7.6, color="#334155", linespacing=1.25, zorder=4)

    png_path = out_dir / "fig0_pipeline_overview.png"
    svg_path = out_dir / "fig0_pipeline_overview.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved overview figure: {png_path} & {svg_path}")
    return png_path, svg_path


if __name__ == "__main__":
    generate_overview_figure()
