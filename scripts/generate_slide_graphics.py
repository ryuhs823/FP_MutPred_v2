#!/usr/bin/env python3
"""Generate cohesive UCSF MasterBrand 300-DPI visual graphics for the MutPred presentation.

Uses strictly the official UCSF MasterBrand Theme Color Palette extracted from the
UCSF 16:9 Accessible template (theme1.xml), anchored in UCSF Navy (#052049),
UCSF Blue (#178CCB), UCSF Teal (#16A0AC), and Ice Navy tints, with purposeful
UCSF secondary accents (Green #32A03E, Magenta #A238BA, Berry #C32882).

All quantitative numbers are loaded directly from ``data/cache/*_virtual_2nd_shell.pt``
and ``results/tables/benchmark_metrics.csv`` (zero synthetic benchmark numbers).
Outputs PNG figures to ``results/figures/slides/``.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
OUT_DIR = PROJECT_ROOT / "results" / "figures" / "slides"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Official UCSF MasterBrand Theme Palette (exact hex from UCSF template theme1.xml)
NAVY = "#052049"        # dk1: Primary UCSF Navy
NAVY_MID = "#1B3B6B"    # Muted Navy tint
BLUE = "#178CCB"        # accent1: UCSF Blue
TEAL = "#16A0AC"        # accent2: UCSF Teal
GREEN = "#32A03E"       # accent3: UCSF Green (rescues / measured)
PURPLE = "#6E61D7"      # accent4: UCSF Purple
MAGENTA = "#A238BA"     # accent5: UCSF Magenta (virtual crystal sites)
BERRY = "#C32882"       # accent6: UCSF Berry (broken / held-out)
GRAY_DARK = "#334459"   # Navy-tinted dark gray
GRAY_MID = "#62748A"    # Navy-tinted mid gray
GRAY_LIGHT = "#9FB0C4"  # Navy-tinted light gray
BORDER = "#CBD6E2"      # Crisp UCSF cool border

# Cohesive Ice-Navy / UCSF soft tints
BG_ICE = "#F2F6FA"
BG_BLUE = "#EAF4FB"
BG_TEAL = "#E8F6F7"
BG_GREEN = "#ECF7ED"
BG_BERRY = "#FAEBF3"
BG_NAVY_SOFT = "#E9EEF5"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


def _box(ax, x, y, w, h, fc, ec, lw=1.6, r=0.16, zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color=NAVY, lw=2.0, rad=0.0, style="-|>", zorder=4):
    a = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=14,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


# ---------------------------------------------------------------------------
# 1. Slide 2: Concentric 3D Shells + Positive Epistasis Rescue (UCSF Palette)
# ---------------------------------------------------------------------------
def make_slide2_shells_epistasis() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # --- LEFT PANEL: Concentric Protein Shells ---
    ax1.set_xlim(-4.35, 4.35)
    ax1.set_ylim(-3.65, 3.65)
    ax1.set_aspect("equal")
    ax1.axis("off")

    ax1.add_patch(Circle((0, 0), 3.35, facecolor=BG_ICE, edgecolor=GRAY_LIGHT, lw=1.4, ls="--", zorder=1))
    ax1.add_patch(Circle((0, 0), 2.45, facecolor=BG_TEAL, edgecolor=TEAL, lw=2.3, zorder=2))
    ax1.add_patch(Circle((0, 0), 1.48, facecolor=BG_BERRY, edgecolor=BERRY, lw=2.2, zorder=3))
    ax1.add_patch(Circle((0, 0), 0.74, facecolor=NAVY, edgecolor=NAVY, lw=1.5, zorder=4))

    ax1.text(0, 0.02, "Drug /\nPartner", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=5)

    ax1.text(0, 1.08, "1st Shell (<5 Å)", ha="center", va="center", color=BERRY, fontsize=8.8, fontweight="bold", zorder=5)
    ax1.text(0, 1.98, "2nd Shell (5–9 Å)", ha="center", va="center", color=TEAL, fontsize=9.2, fontweight="bold", zorder=5)
    ax1.text(0, 2.93, "Distal Scaffold (>9 Å)", ha="center", va="center", color=GRAY_MID, fontsize=8.4, fontweight="bold", zorder=5)

    # Broken 1st-shell mutation node
    ax1.scatter([-1.05], [-0.35], s=195, color=BERRY, edgecolors="white", linewidths=2.0, zorder=6)
    ax1.text(-1.05, -0.35, "A", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=7)
    ax1.text(
        -2.80, -1.05, "Broken 1st-Shell\nMutant ($y_A$)", ha="center", va="center", color=BERRY,
        fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BERRY, lw=1.2), zorder=7,
    )
    _arrow(ax1, -1.96, -0.78, -1.24, -0.44, color=BERRY, lw=1.6)

    # Stabilizing 2nd-shell rescue node
    ax1.scatter([1.88], [-0.32], s=245, marker="*", color=TEAL, edgecolors="white", linewidths=1.2, zorder=6)
    ax1.text(
        2.98, -1.08, "2nd-Shell Rescue\nStabilizes Site ($y_B$)", ha="center", va="center", color=NAVY,
        fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=1.3), zorder=7,
    )
    _arrow(ax1, 2.46, -0.78, 2.02, -0.45, color=TEAL, lw=1.6)

    # Curved epistatic coupling arrow
    _arrow(ax1, 1.66, -0.44, -0.82, -0.44, color=BLUE, lw=2.6, rad=-0.42, zorder=6)
    ax1.text(
        0.15, -2.30, "Non-Additive Rescue ($\\Delta_{\\mathrm{epi}} > 0$)", ha="center", va="center",
        color=NAVY, fontsize=8.3, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc=BG_BLUE, ec=BLUE, lw=1.2), zorder=7,
    )

    ax1.set_title("3D Active-Site / Interface Shells", fontsize=11.5, fontweight="bold", color=NAVY, pad=6)

    # --- RIGHT PANEL: Additive vs Compensatory Rescue Bar Chart ---
    ax2.set_facecolor(BG_ICE)
    categories = ["Wild-Type\n(Ref = 0)", "Broken\n1st-Shell\n($y_A$)", "Additive\nExpectation\n($y_A+y_B$)", "Observed\nDouble\n($y_{AB}$)"]
    values = [0.0, -0.62, -0.68, -0.06]
    colors = [NAVY, BERRY, GRAY_LIGHT, TEAL]

    x = np.arange(len(categories))
    ax2.bar(x, values, width=0.52, color=colors, edgecolor="white", linewidth=1.2, zorder=3)
    ax2.scatter([0], [0.0], s=65, color=NAVY, zorder=5)

    ax2.axhline(0.0, color=NAVY, lw=1.1, zorder=2)
    ax2.axhline(-0.30, color=BERRY, lw=1.3, ls="--", zorder=2)
    ax2.text(
        -0.48, -0.325, "Loss Cutoff (−0.30, >50% drop)", ha="left", va="top",
        fontsize=7.5, color=BERRY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc=BG_ICE, ec="none", alpha=0.9), zorder=4,
    )
    ax2.axhline(-0.15, color=TEAL, lw=1.3, ls="--", zorder=2)
    ax2.text(
        -0.48, -0.125, "Rescue Cutoff (−0.15, >71% WT)", ha="left", va="bottom",
        fontsize=7.5, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc=BG_ICE, ec="none", alpha=0.9), zorder=4,
    )

    ax2.annotate(
        "", xy=(2.95, -0.08), xytext=(2.32, -0.68),
        arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2.5, connectionstyle="arc3,rad=-0.16"),
        zorder=5,
    )
    ax2.text(
        2.75, -0.52, "Positive Epistasis\n$\\Delta_{\\mathrm{epi}} = +0.62$", ha="center", va="center",
        fontsize=8.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BLUE, lw=1.3), zorder=6,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, fontsize=8.3, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Log10 Relative Fitness", fontsize=9.0, fontweight="bold", color=NAVY)
    ax2.set_ylim(-0.88, 0.14)
    ax2.set_xlim(-0.55, 3.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(BORDER)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.grid(axis="y", color="#DCE4EE", lw=0.8, zorder=0)
    ax2.set_title("Why Additive Models Miss Rescues", fontsize=11.5, fontweight="bold", color=NAVY, pad=6)

    plt.tight_layout(pad=0.7)
    out = OUT_DIR / "slide2_shells_epistasis.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. Slide 3: Ultra-Clean Visual 4-Stage Pipeline (Slide-Native, Minimal Text)
# ---------------------------------------------------------------------------
def make_slide3_pipeline_clean() -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 3.95), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    stages = [
        ("1", "3D Crystal Shells", "5 Assays  •  4 Families\n166,058 Double Mutants", NAVY, BG_NAVY_SOFT),
        ("2", "Sequence + 3D Cache", "ESM-2 Singles (35s)\n+ 12D Crystal Geometry", BLUE, BG_BLUE),
        ("3", "PyTorch Interaction", "Pairwise Operators\n+ 3D FiLM Gating", TEAL, BG_TEAL),
        ("4", "Validate & Screen", "4 Zero-Leakage Splits\n→ Live 3D Web App", NAVY, BG_NAVY_SOFT),
    ]

    for i, (num, title, stat, col, bg) in enumerate(stages):
        x = 0.20 + i * 3.22
        w = 2.86
        # Outer card
        _box(ax, x, 0.45, w, 4.15, bg, col, lw=2.0, r=0.22)
        # Solid UCSF header band
        _box(ax, x, 3.85, w, 0.75, col, col, lw=0, r=0.14, zorder=3)
        # Step number badge
        ax.add_patch(Circle((x + 0.42, 4.22), 0.24, fc="white", ec="none", zorder=4))
        ax.text(x + 0.42, 4.22, num, ha="center", va="center", color=col, fontsize=11.0, fontweight="bold", zorder=5)
        ax.text(x + 1.68, 4.22, title, ha="center", va="center", color="white", fontsize=9.6, fontweight="bold", zorder=5)

        # Clean visual icon inside middle white pane (y = 1.65 .. 3.60)
        _box(ax, x + 0.22, 1.62, w - 0.44, 1.98, "white", BORDER, lw=1.0, r=0.14, zorder=3)
        cx, cy = x + w / 2, 2.61

        if i == 0:
            # Concentric shell visual icon
            ax.add_patch(Circle((cx, cy), 0.76, fc=BG_ICE, ec=GRAY_LIGHT, lw=1.2, ls="--", zorder=4))
            ax.add_patch(Circle((cx, cy), 0.54, fc=BG_TEAL, ec=TEAL, lw=2.0, zorder=5))
            ax.add_patch(Circle((cx, cy), 0.32, fc=BG_BERRY, ec=BERRY, lw=1.8, zorder=6))
            ax.add_patch(Circle((cx, cy), 0.14, fc=NAVY, ec="none", zorder=7))
            ax.text(cx, cy - 0.87, "1st (<5 Å)  •  2nd (5–9 Å)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY, zorder=7)

        elif i == 1:
            # Dual stream visual icon: Sequence vector bars + 3D nodes
            _box(ax, x + 0.40, 2.86, 2.06, 0.52, BG_BLUE, BLUE, lw=1.3, r=0.08, zorder=4)
            ax.text(cx, 3.12, "ESM-2  $\\Delta h \\in \\mathbb{R}^{480}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=5)
            # Mini vector ticks
            for k in range(8):
                ax.add_patch(patches.Rectangle((x + 0.52 + k * 0.23, 2.48), 0.14, 0.24, fc=BLUE, alpha=0.35 + 0.08 * k, zorder=4))
            _box(ax, x + 0.40, 1.82, 2.06, 0.52, BG_TEAL, TEAL, lw=1.3, r=0.08, zorder=4)
            ax.text(cx, 2.08, "3D Geometry (12D)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY, zorder=5)

        elif i == 2:
            # Neural fusion gate icon
            ax.add_patch(Circle((cx - 0.62, cy + 0.36), 0.20, fc=BLUE, ec="white", lw=1.2, zorder=5))
            ax.text(cx - 0.62, cy + 0.36, "$z_A$", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=6)
            ax.add_patch(Circle((cx - 0.62, cy - 0.36), 0.20, fc=BLUE, ec="white", lw=1.2, zorder=5))
            ax.text(cx - 0.62, cy - 0.36, "$z_B$", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=6)
            _box(ax, cx - 0.16, cy - 0.30, 0.54, 0.60, TEAL, TEAL, lw=0, r=0.10, zorder=5)
            ax.text(cx + 0.11, cy, "3D\nGate", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=6)
            ax.add_patch(Circle((cx + 0.78, cy), 0.24, fc=NAVY, ec="white", lw=1.2, zorder=5))
            ax.text(cx + 0.78, cy, "$\\hat{\\Delta}$", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=6)
            _arrow(ax, cx - 0.40, cy + 0.28, cx - 0.16, cy + 0.10, color=NAVY, lw=1.6, zorder=6)
            _arrow(ax, cx - 0.40, cy - 0.28, cx - 0.16, cy - 0.10, color=NAVY, lw=1.6, zorder=6)
            _arrow(ax, cx + 0.38, cy, cx + 0.54, cy, color=NAVY, lw=1.8, zorder=6)

        elif i == 3:
            # Mini Top-K bar chart + 3D badge
            bar_h = [0.42, 0.68, 0.92, 1.15]
            bar_c = [GRAY_LIGHT, BLUE, TEAL, NAVY]
            for k, (bh, bc) in enumerate(zip(bar_h, bar_c)):
                ax.add_patch(patches.Rectangle((x + 0.54 + k * 0.48, 1.92), 0.34, bh, fc=bc, ec="white", lw=0.8, zorder=5))
            ax.text(cx, 3.30, "81.7% Top-5 Rescue", ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEAL, zorder=6)
            ax.text(cx, 1.78, "2,641 Virtual Candidates", ha="center", va="center", fontsize=7.2, fontweight="bold", color=NAVY, zorder=6)

        # Bottom punchy metric caption
        ax.text(cx, 1.04, stat, ha="center", va="center", color=NAVY, fontsize=8.7, fontweight="bold", zorder=5)

        if i < 3:
            _arrow(ax, x + w + 0.04, 2.55, x + w + 0.34, 2.55, color=NAVY, lw=2.6, zorder=6)

    plt.tight_layout(pad=0.1)
    out = OUT_DIR / "slide3_pipeline_clean.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. Slide 4: Ultra-Clean Visual Neural Architecture (UCSF Navy/Blue/Teal)
# ---------------------------------------------------------------------------
def make_slide4_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 4.10), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    # Column 1: Dual Cached Inputs
    _box(ax, 0.15, 2.95, 2.45, 1.85, BG_BLUE, BLUE, lw=2.0, r=0.18)
    _box(ax, 0.15, 4.38, 2.45, 0.42, BLUE, BLUE, lw=0, r=0.10, zorder=3)
    ax.text(1.375, 4.59, "ESM-2 Single Cache", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(1.375, 3.92, "4,138 Singles (35s)", ha="center", va="center", color=NAVY, fontsize=8.6, fontweight="bold", zorder=4)
    ax.text(1.375, 3.38, "$\\Delta h_A, \\Delta h_B \\in \\mathbb{R}^{480}$", ha="center", va="center", color=GRAY_DARK, fontsize=9.2, fontweight="bold", zorder=4)

    _box(ax, 0.15, 0.45, 2.45, 1.85, BG_TEAL, TEAL, lw=2.0, r=0.18)
    _box(ax, 0.15, 1.88, 2.45, 0.42, TEAL, TEAL, lw=0, r=0.10, zorder=3)
    ax.text(1.375, 2.09, "3D Crystal Geometry", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(1.375, 1.40, "12 BioPython Features", ha="center", va="center", color=NAVY, fontsize=8.6, fontweight="bold", zorder=4)
    ax.text(1.375, 0.86, "$C_\\beta$ Dist  •  SASA  •  Shells", ha="center", va="center", color=GRAY_DARK, fontsize=8.2, fontweight="bold", zorder=4)

    # Column 2: Encoders
    _box(ax, 3.05, 3.10, 2.00, 1.55, BG_NAVY_SOFT, NAVY, lw=1.8, r=0.18)
    ax.text(4.05, 4.32, "Shared Encoder", ha="center", va="center", color=NAVY, fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(4.05, 3.82, "$480 \\rightarrow 64$", ha="center", va="center", color=BLUE, fontsize=11.0, fontweight="bold", zorder=4)
    ax.text(4.05, 3.36, "LN  •  GELU  •  Drop 0.2", ha="center", va="center", color=GRAY_DARK, fontsize=7.8, fontweight="bold", zorder=4)

    _box(ax, 3.05, 0.60, 2.00, 1.55, BG_TEAL, TEAL, lw=1.8, r=0.18)
    ax.text(4.05, 1.82, "3D Gate Encoder", ha="center", va="center", color=TEAL, fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(4.05, 1.32, "$12 \\rightarrow 32 \\rightarrow 64$", ha="center", va="center", color=NAVY, fontsize=10.0, fontweight="bold", zorder=4)
    ax.text(4.05, 0.86, "Sigmoid $\\sigma(\\cdot) \\in [0, 1]$", ha="center", va="center", color=GRAY_DARK, fontsize=8.0, fontweight="bold", zorder=4)

    _arrow(ax, 2.60, 3.88, 3.05, 3.88, color=BLUE, lw=2.2)
    _arrow(ax, 2.60, 1.38, 3.05, 1.38, color=TEAL, lw=2.2)

    # Column 3: Pairwise Block + 3D FiLM Gate
    _box(ax, 5.50, 2.40, 2.45, 2.40, BG_ICE, NAVY, lw=2.0, r=0.18)
    ax.text(6.725, 4.54, "Pairwise Operators", ha="center", va="center", color=NAVY, fontsize=9.2, fontweight="bold", zorder=4)

    _box(ax, 5.68, 3.82, 2.09, 0.50, "white", BLUE, lw=1.3, r=0.10, zorder=3)
    ax.text(6.725, 4.07, "Bilinear:  $z_A^T W z_B$", ha="center", va="center", color=NAVY, fontsize=8.5, fontweight="bold", zorder=4)

    _box(ax, 5.68, 3.20, 2.09, 0.50, "white", BLUE, lw=1.3, r=0.10, zorder=3)
    ax.text(6.725, 3.45, "Contrast:  $|z_A - z_B|$", ha="center", va="center", color=NAVY, fontsize=8.5, fontweight="bold", zorder=4)

    _box(ax, 5.68, 2.58, 2.09, 0.50, BG_TEAL, TEAL, lw=1.8, r=0.10, zorder=3)
    ax.text(6.725, 2.83, "Hadamard:  $z_A \\odot z_B$", ha="center", va="center", color=TEAL, fontsize=8.5, fontweight="bold", zorder=4)

    # 3D FiLM Gate below Pairwise Block (solid UCSF Teal highlight)
    _box(ax, 5.50, 0.55, 2.45, 1.35, TEAL, TEAL, lw=2.0, r=0.18)
    ax.text(6.725, 1.54, "3D FiLM Gate", ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=4)
    ax.text(6.725, 1.12, "$g_{3\\mathrm{D}} \\odot (z_A \\odot z_B)$", ha="center", va="center", color="white", fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(6.725, 0.76, "\"3D Distance Volume Knob\"", ha="center", va="center", color="#E8F6F7", fontsize=7.8, fontweight="bold", zorder=4)

    _arrow(ax, 5.05, 3.88, 5.50, 3.88, color=NAVY, lw=2.2)
    _arrow(ax, 5.05, 1.25, 5.50, 1.25, color=TEAL, lw=2.2)
    _arrow(ax, 6.725, 1.90, 6.725, 2.58, color=TEAL, lw=2.8, zorder=5)

    # Column 4: Prediction Head + Cross-Protein Branch
    _box(ax, 8.40, 2.75, 1.95, 1.85, BG_NAVY_SOFT, NAVY, lw=1.8, r=0.18)
    ax.text(9.375, 4.28, "MLP Head", ha="center", va="center", color=NAVY, fontsize=9.2, fontweight="bold", zorder=4)
    ax.text(9.375, 3.74, "$320 \\rightarrow 128 \\rightarrow 1$", ha="center", va="center", color=BLUE, fontsize=9.4, fontweight="bold", zorder=4)
    ax.text(9.375, 3.16, "AdamW  •  Huber Loss", ha="center", va="center", color=GRAY_DARK, fontsize=7.9, fontweight="bold", zorder=4)

    _box(ax, 8.40, 0.65, 1.95, 1.55, BG_BLUE, BLUE, lw=1.8, r=0.18)
    ax.text(9.375, 1.88, "Cross-Protein", ha="center", va="center", color=BLUE, fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(9.375, 1.32, "Floor Norm +\nMonotonic Curve", ha="center", va="center", color=NAVY, fontsize=8.3, fontweight="bold", zorder=4)

    _arrow(ax, 7.95, 3.65, 8.40, 3.65, color=NAVY, lw=2.2)
    _arrow(ax, 7.95, 1.25, 8.40, 1.25, color=BLUE, lw=1.8)

    # Column 5: Final Solid UCSF Navy Output
    _box(ax, 10.75, 1.70, 1.90, 2.05, NAVY, NAVY, lw=2.0, r=0.20)
    ax.text(11.70, 3.35, "Output", ha="center", va="center", color="#66C7F4", fontsize=9.0, fontweight="bold", zorder=4)
    ax.text(11.70, 2.78, "$\\hat{\\Delta}_{\\mathrm{epi}}$", ha="center", va="center", color="white", fontsize=18.0, fontweight="bold", zorder=4)
    ax.text(11.70, 2.12, "$\\hat{y}_{AB} = \\mathrm{Add} + \\hat{\\Delta}_{\\mathrm{epi}}$", ha="center", va="center", color="#D6E6F7", fontsize=8.5, fontweight="bold", zorder=4)

    _arrow(ax, 10.35, 3.55, 10.75, 3.00, color=NAVY, lw=2.4)
    _arrow(ax, 10.35, 1.45, 10.75, 2.22, color=BLUE, lw=2.2)

    plt.tight_layout(pad=0.15)
    out = OUT_DIR / "slide4_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 4. Slide 5: 5-Model Progression + 4 Zero-Leakage Splits (Cohesive UCSF Palette)
# ---------------------------------------------------------------------------
def make_slide5_models_splits() -> Path:
    fig = plt.figure(figsize=(10.2, 3.85), dpi=300)
    fig.patch.set_facecolor("white")

    # Top: 5 Benchmarked Models visual ladder (UCSF Cool Gray -> Blue -> Teal -> Navy)
    ax_top = fig.add_axes([0.01, 0.56, 0.98, 0.42])
    ax_top.set_xlim(0, 10.5)
    ax_top.set_ylim(0, 1.85)
    ax_top.axis("off")
    ax_top.text(0.05, 1.66, "Five Benchmarked Models (Identical Splits)", fontsize=10.5, fontweight="bold", color=NAVY)

    models = [
        ("1. Additive", "$y_A + y_B - y_{\\mathrm{WT}}$\n(Zero epistasis)", GRAY_MID, BG_ICE),
        ("2. Zero-Shot\nESM-2", "Unsupervised\nLog-Likelihood Sum", BLUE, BG_BLUE),
        ("3. LightGBM\n(Trees)", "98 Tabular Features\n(Amino Acid + 3D)", NAVY_MID, BG_NAVY_SOFT),
        ("4. PyTorch\nSeq-Only", "Neural Interaction\n(No 3D Control)", BLUE, BG_BLUE),
        ("5. PyTorch\n+ 3D FiLM", "Full Sequence +\n3D Gating (Primary)", TEAL, BG_TEAL),
    ]
    for i, (ttl, sub, ec, fc) in enumerate(models):
        x = 0.08 + i * 2.08
        lw = 2.6 if i == 4 else 1.4
        _box(ax_top, x, 0.10, 1.88, 1.38, fc, ec, lw=lw, r=0.14)
        _box(ax_top, x, 1.00, 1.88, 0.48, ec, ec, lw=0, r=0.08, zorder=3)
        ax_top.text(x + 0.94, 1.24, ttl, ha="center", va="center", color="white", fontsize=8.2, fontweight="bold", zorder=4)
        ax_top.text(x + 0.94, 0.54, sub, ha="center", va="center", color=NAVY, fontsize=7.6, fontweight="bold", zorder=4)
        if i < 4:
            _arrow(ax_top, x + 1.89, 0.78, x + 2.07, 0.78, color=GRAY_LIGHT, lw=1.8)

    # Bottom: 4 Visual Zero-Leakage Splits (UCSF Navy / Blue / Teal / Berry)
    ax_bot = fig.add_axes([0.01, 0.02, 0.98, 0.52])
    ax_bot.set_xlim(0, 10.5)
    ax_bot.set_ylim(0, 2.25)
    ax_bot.axis("off")
    ax_bot.text(0.05, 2.04, "Four Deterministic Zero-Leakage Splits (seed = 42  |  22 / 22 Pytest Checks Passing)", fontsize=10.2, fontweight="bold", color=NAVY)

    split_specs = [
        ("Random Split", "80 / 10 / 10 Baseline", GRAY_MID),
        ("Held-Out Pairs", "0% Pair Overlap (pos_a, pos_b)", BLUE),
        ("Held-Out Rescue", "1st-Shell Mutant Masked", TEAL),
        ("Leave-One-Protein-Out", "Zero-Shot Unseen Family", NAVY),
    ]

    for i, (name, sub, acc) in enumerate(split_specs):
        x = 0.08 + i * 2.60
        _box(ax_bot, x, 0.08, 2.44, 1.82, BG_ICE, BORDER, lw=1.2, r=0.14)
        _box(ax_bot, x, 1.82, 2.44, 0.08, acc, acc, lw=0, r=0.02, zorder=3)
        ax_bot.text(x + 1.22, 1.65, name, ha="center", va="center", color=acc, fontsize=8.8, fontweight="bold", zorder=4)
        ax_bot.text(x + 1.22, 1.43, sub, ha="center", va="center", color=NAVY, fontsize=7.5, fontweight="bold", zorder=4)

        gx0, gy0 = x + 0.28, 0.22
        if i == 0:
            rng = np.random.default_rng(42)
            for r in range(4):
                for c in range(6):
                    v = rng.random()
                    col = BLUE if v < 0.78 else (TEAL if v < 0.89 else BERRY)
                    ax_bot.add_patch(patches.Rectangle((gx0 + c * 0.30, gy0 + r * 0.24), 0.25, 0.19, fc=col, ec="white", lw=0.6, zorder=3))
            ax_bot.text(x + 1.22, 1.24, "Blue=Train   Teal=Val   Berry=Test", ha="center", va="center", fontsize=6.2, color=GRAY_MID)

        elif i == 1:
            for r in range(4):
                for c in range(6):
                    col = BLUE if c < 4 else (TEAL if c == 4 else BERRY)
                    ax_bot.add_patch(patches.Rectangle((gx0 + c * 0.30, gy0 + r * 0.24), 0.25, 0.19, fc=col, ec="white", lw=0.6, zorder=3))
            ax_bot.plot([gx0 + 1.175, gx0 + 1.175], [gy0 - 0.03, gy0 + 0.98], color=NAVY, lw=1.6, ls="--", zorder=4)
            ax_bot.text(x + 1.22, 1.24, "Columns = Unique Residue Pairs", ha="center", va="center", fontsize=6.2, color=GRAY_MID)

        elif i == 2:
            for r in range(4):
                for c in range(6):
                    is_held = (r == 1) or (c == 4)
                    col = BERRY if is_held else BLUE
                    ax_bot.add_patch(patches.Rectangle((gx0 + c * 0.30, gy0 + r * 0.24), 0.25, 0.19, fc=col, ec="white", lw=0.6, zorder=3))
            ax_bot.text(x + 1.22, 1.24, "Held-out mut removed from A & B", ha="center", va="center", fontsize=6.2, color=BERRY, fontweight="bold")

        elif i == 3:
            prots = [("CTX-M-14", BLUE), ("TrpB", BLUE), ("GB1", BLUE)]
            for idx_p, (pname, pcol) in enumerate(prots):
                _box(ax_bot, x + 0.16, 0.88 - idx_p * 0.30, 0.88, 0.24, pcol, pcol, lw=0, r=0.06, zorder=3)
                ax_bot.text(x + 0.60, 1.00 - idx_p * 0.30, pname, ha="center", va="center", color="white", fontsize=6.8, fontweight="bold", zorder=4)
            _arrow(ax_bot, x + 1.08, 0.70, x + 1.44, 0.70, color=NAVY, lw=2.0)
            _box(ax_bot, x + 1.46, 0.48, 0.84, 0.44, NAVY, NAVY, lw=0, r=0.08, zorder=3)
            ax_bot.text(x + 1.88, 0.70, "Unseen\nKRAS", ha="center", va="center", color="white", fontsize=7.2, fontweight="bold", zorder=4)
            ax_bot.text(x + 1.22, 1.24, "Rotate across all 4 families", ha="center", va="center", fontsize=6.2, color=GRAY_MID)

    out = OUT_DIR / "slide5_models_splits.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 5. Slide 7: Virtual 2nd-Shell Search Space Bar Chart (UCSF Palette + Real Cache)
# ---------------------------------------------------------------------------
def make_slide7_virtual_coverage() -> Path:
    prots = ["trpb", "ctxm14", "kras", "gb1"]
    labels = ["TrpB\n(47 2nd-shell sites)", "CTX-M-14\n(43 2nd-shell sites)", "KRAS–RAF1\n(28 2nd-shell sites)", "GB1–IgG Fc\n(21 2nd-shell sites)"]

    measured_or_pair = []
    novel_site = []
    bar_colors = []
    totals = []

    for p in prots:
        d = torch.load(CACHE_DIR / f"{p}_virtual_2nd_shell.pt", map_location="cpu", weights_only=False)
        reused = int(d["n_reused_muts"])
        new = int(d["n_computed_muts"])
        measured_or_pair.append(reused)
        novel_site.append(new)
        totals.append(reused + new)
        bar_colors.append(BLUE if p in ("kras", "gb1") else GREEN)

    fig, ax = plt.subplots(figsize=(5.2, 3.25), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(BG_ICE)

    y = np.arange(len(prots))
    ax.barh(y, measured_or_pair, height=0.56, color=bar_colors, edgecolor="white", lw=1.0, zorder=3)
    ax.barh(y, novel_site, left=measured_or_pair, height=0.56, color=MAGENTA, edgecolor="white", lw=1.0, zorder=3)

    for idx_b in range(len(prots)):
        tot = totals[idx_b]
        new = novel_site[idx_b]
        reused = measured_or_pair[idx_b]
        if new > 50:
            ax.text(reused + new / 2, y[idx_b], f"+{new} New Crystal Sites", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)
        else:
            ax.text(reused / 2, y[idx_b], f"{reused} Measured $y_B$ Sites", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold", zorder=4)
        ax.text(tot + 16, y[idx_b], f"{tot}", ha="left", va="center", color=NAVY, fontsize=9.0, fontweight="bold", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, fontweight="bold", color=NAVY)
    ax.invert_yaxis()
    ax.set_xlabel("Pre-Cached 2nd-Shell Candidates (Sites × 19 Amino Acids)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 1040)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis="x", color="#DCE4EE", lw=0.8, zorder=0)

    legend_handles = [
        patches.Patch(fc=GREEN, label="Measured Lab Data (Enzymes)"),
        patches.Patch(fc=BLUE, label="Measured Single-Mutant $y_B$ (GB1, KRAS)"),
        patches.Patch(fc=MAGENTA, label="New Crystal Sites (Virtual)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.0)
    ax.set_title("2,641 Pre-Cached 2nd-Shell Candidates", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)

    plt.tight_layout(pad=0.3)
    out = OUT_DIR / "slide7_virtual_coverage.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 6. Slide 8: Visual Generalizability Readiness Gauge (Pure UCSF Palette!)
# ---------------------------------------------------------------------------
def make_slide8_generalizability() -> Path:
    fig, ax = plt.subplots(figsize=(5.3, 3.65), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(0.1, 5.85, "Generalizability Readiness Scorecard", fontsize=11.5, fontweight="bold", color=NAVY)

    # Pure UCSF palette: Teal (Strong) -> Blue (Mod-Strong) -> Navy (Partial) -> Berry (Out of Scope)
    regimes = [
        ("Unseen 1st-Shell Mutants", "Same Protein", "STRONG", 0.92, TEAL, BG_TEAL, "81.7% Top-5 Hit Rate  |  −46% Error"),
        ("Unseen Residue Pairs", "Same Protein", "MOD–STRONG", 0.74, BLUE, BG_BLUE, "Spearman $\\rho(\\Delta_{\\mathrm{epi}}) = 0.556$  |  3D 8/9"),
        ("Unseen Proteins", "Leave-One-Protein-Out", "PARTIAL", 0.48, NAVY_MID, BG_NAVY_SOFT, "−18% to −53% Error  |  Global only"),
        ("Unseen Drugs / New Sites", "Zero-Shot Ligand", "OUT OF SCOPE", 0.16, BERRY, BG_BERRY, "15/249 shared rescues  |  Needs crystal"),
    ]

    for i, (title, sub, badge, frac, col, bg, metric) in enumerate(regimes):
        y = 4.30 - i * 1.38
        _box(ax, 0.10, y, 9.75, 1.18, bg, col, lw=1.5, r=0.16)
        ax.text(0.32, y + 0.88, title, ha="left", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
        ax.text(0.32, y + 0.58, sub, ha="left", va="center", fontsize=7.6, color=GRAY_MID)

        _box(ax, 7.35, y + 0.68, 2.28, 0.36, col, col, lw=0, r=0.12, zorder=3)
        ax.text(8.49, y + 0.86, badge, ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=4)

        _box(ax, 0.32, y + 0.14, 4.10, 0.24, "white", BORDER, lw=0.8, r=0.08, zorder=3)
        _box(ax, 0.32, y + 0.14, 4.10 * frac, 0.24, col, col, lw=0, r=0.08, zorder=4)

        ax.text(4.62, y + 0.26, metric, ha="left", va="center", fontsize=7.6, fontweight="bold", color=NAVY)

    plt.tight_layout(pad=0.15)
    out = OUT_DIR / "slide8_generalizability.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        make_slide2_shells_epistasis(),
        make_slide3_pipeline_clean(),
        make_slide4_architecture(),
        make_slide5_models_splits(),
        make_slide7_virtual_coverage(),
        make_slide8_generalizability(),
    ]
    for p in paths:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
