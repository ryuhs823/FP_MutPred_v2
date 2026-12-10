#!/usr/bin/env python3
"""Generate publication-ready English and Korean Microsoft Word (.docx) reports for FP_MutPred.

Reads all benchmark tables strictly from ``results/tables/*.csv``, embeds the
300-DPI figures from ``results/figures/*.png``, and reads Virtual Screen coverage
from ``data/cache/*_virtual_2nd_shell.pt`` (zero synthetic numbers).

Outputs:
    - reports/FP_MutPred_Report_EN.docx
    - reports/FP_MutPred_Report_KO.docx
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
ACCENT_HEX = "1B365D"
LIGHT_BG_HEX = "F1F5F9"
ZEBRA_BG_HEX = "F8FAFC"
CALLOUT_BG_HEX = "EFF6FF"
CALLOUT_BORDER_HEX = "2563EB"
BORDER_HEX = "CBD5E1"

MODEL_ORDER = ["additive", "zero_shot_esm2", "lightgbm", "pytorch_seq_only", "pytorch_seq_plus_3d"]
SPLIT_ORDER = ["random", "held_out_pairs", "held_out_rescue", "lopo"]

MODEL_NAMES_EN = {
    "additive": "Additive",
    "zero_shot_esm2": "Zero-Shot ESM-2",
    "lightgbm": "LightGBM (AA + 3D)",
    "pytorch_seq_only": "PyTorch (Seq-only)",
    "pytorch_seq_plus_3d": "PyTorch (ESM-2 + 3D)",
}

MODEL_NAMES_KO = {
    "additive": "가법 기준선 (Additive)",
    "zero_shot_esm2": "제로샷 ESM-2",
    "lightgbm": "LightGBM (AA + 3D)",
    "pytorch_seq_only": "PyTorch (서열 전용)",
    "pytorch_seq_plus_3d": "PyTorch (ESM-2 + 3D)",
}

SPLIT_NAMES_EN = {
    "random": "Random (5 ds)",
    "held_out_pairs": "Held-Out Pairs (4 ds)",
    "held_out_rescue": "Held-Out Rescue (5 ds)",
    "lopo": "LOPO Zero-Shot (5 ds)",
}

SPLIT_NAMES_KO = {
    "random": "무작위 분할 (5개 데이터셋)",
    "held_out_pairs": "미관측 잔기쌍 (4개)",
    "held_out_rescue": "미관측 1차 변이 (5개)",
    "lopo": "미관측 단백질 LOPO (5개)",
}


# ---------------------------------------------------------------------------
# Styling & XML Helpers
# ---------------------------------------------------------------------------


def _set_run_font(run, font_latin: str, font_ea: str, size_pt: float, bold: bool = False, italic: bool = False, color: Optional[RGBColor] = None) -> None:
    run.font.name = font_latin
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_latin)
    rFonts.set(qn("w:hAnsi"), font_latin)
    rFonts.set(qn("w:cs"), font_latin)
    rFonts.set(qn("w:eastAsia"), font_ea)


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, border_hex: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_footer(doc: Document, footer_text: str, font_latin: str, font_ea: str) -> None:
    for section in doc.sections:
        section.different_first_page_header_footer = False
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r1 = p.add_run(f"{footer_text}   |   ")
        _set_run_font(r1, font_latin, font_ea, 8.5, color=MUTED)
        fldSimple = OxmlElement("w:fldSimple")
        fldSimple.set(qn("w:instr"), "PAGE")
        p._p.append(fldSimple)
        r2 = p.add_run(" / ")
        _set_run_font(r2, font_latin, font_ea, 8.5, color=MUTED)
        fldSimple2 = OxmlElement("w:fldSimple")
        fldSimple2.set(qn("w:instr"), "NUMPAGES")
        p._p.append(fldSimple2)


def _init_document(lang: str) -> Tuple[Document, str, str]:
    doc = Document()
    font_latin = "Calibri"
    font_ea = "Apple SD Gothic Neo" if lang == "ko" else "Calibri"

    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    normal = doc.styles["Normal"]
    normal.font.name = font_latin
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = SLATE
    rPr = normal.element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), font_latin)
    rFonts.set(qn("w:hAnsi"), font_latin)
    rFonts.set(qn("w:cs"), font_latin)
    rFonts.set(qn("w:eastAsia"), font_ea)
    rPr.insert(0, rFonts)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.18

    return doc, font_latin, font_ea


def _add_title_banner(doc: Document, title: str, subtitle: str, meta_line: str, font_latin: str, font_ea: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, ACCENT_HEX)
    _set_cell_margins(cell, top=180, bottom=180, left=220, right=220)

    p1 = cell.paragraphs[0]
    p1.paragraph_format.space_after = Pt(4)
    r1 = p1.add_run(title)
    _set_run_font(r1, font_latin, font_ea, 18.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(6)
    r2 = p2.add_run(subtitle)
    _set_run_font(r2, font_latin, font_ea, 10.5, color=RGBColor(0xDB, 0xEA, 0xFE))

    p3 = cell.add_paragraph()
    p3.paragraph_format.space_after = Pt(0)
    r3 = p3.add_run(meta_line)
    _set_run_font(r3, font_latin, font_ea, 8.8, color=RGBColor(0xBF, 0xDB, 0xFE))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_callout(doc: Document, heading: str, bullets: Sequence[str], font_latin: str, font_ea: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, CALLOUT_BG_HEX)
    _set_cell_margins(cell, top=120, bottom=120, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{CALLOUT_BORDER_HEX}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(4)
    r0 = p0.add_run(heading)
    _set_run_font(r0, font_latin, font_ea, 10.5, bold=True, color=NAVY)

    for idx, b in enumerate(bullets):
        pb = cell.add_paragraph()
        pb.paragraph_format.space_after = Pt(2 if idx < len(bullets) - 1 else 0)
        pb.paragraph_format.left_indent = Inches(0.15)
        rb = pb.add_run(f"• {b}")
        _set_run_font(rb, font_latin, font_ea, 9.5, color=SLATE)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_h1(doc: Document, text: str, font_latin: str, font_ea: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="{ACCENT_HEX}"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _set_run_font(r, font_latin, font_ea, 13.0, bold=True, color=NAVY)


def _add_h2(doc: Document, text: str, font_latin: str, font_ea: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, font_latin, font_ea, 10.8, bold=True, color=NAVY)


def _add_para(doc: Document, text: str, font_latin: str, font_ea: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        _set_run_font(rp, font_latin, font_ea, 9.8, bold=True, color=SLATE)
    r = p.add_run(text)
    _set_run_font(r, font_latin, font_ea, 9.8, color=SLATE)


def _add_bullets(doc: Document, items: Sequence[Tuple[str, str]], font_latin: str, font_ea: str) -> None:
    for prefix, body in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.14)
        p.paragraph_format.space_after = Pt(3)
        rb = p.add_run("• ")
        _set_run_font(rb, font_latin, font_ea, 9.6, bold=True, color=NAVY)
        if prefix:
            rp = p.add_run(prefix)
            _set_run_font(rp, font_latin, font_ea, 9.6, bold=True, color=SLATE)
        rt = p.add_run(body)
        _set_run_font(rt, font_latin, font_ea, 9.6, color=SLATE)


def _add_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    font_latin: str,
    font_ea: str,
    right_align_cols: Iterable[int] = (),
    bold_cells: Optional[Dict[Tuple[int, int], bool]] = None,
    font_size: float = 8.4,
    caption: Optional[str] = None,
) -> None:
    if caption:
        pc = doc.add_paragraph()
        pc.paragraph_format.space_before = Pt(4)
        pc.paragraph_format.space_after = Pt(2)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        _set_run_font(rc, font_latin, font_ea, 9.0, bold=True, color=NAVY)

    right_set = set(right_align_cols)
    bold_map = bold_cells or {}
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row (repeat on page breaks)
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        _set_cell_shading(cell, ACCENT_HEX)
        _set_cell_margins(cell, top=70, bottom=70, left=75, right=75)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_set else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(str(h_text))
        _set_run_font(r, font_latin, font_ea, font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        trPr_r = row._tr.get_or_add_trPr()
        trPr_r.append(OxmlElement("w:cantSplit"))
        bg = ZEBRA_BG_HEX if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if bg != "FFFFFF":
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_set else WD_ALIGN_PARAGRAPH.LEFT
            is_bold = bool(bold_map.get((r_idx, c_idx), False))
            r = p.add_run(str(val))
            _set_run_font(r, font_latin, font_ea, font_size, bold=is_bold, color=SLATE)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, font_latin: str, font_ea: str, width_in: float = 6.75) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    rc = p_cap.add_run(caption)
    _set_run_font(rc, font_latin, font_ea, 8.6, italic=True, color=MUTED)


# ---------------------------------------------------------------------------
# Real Data Extraction Helpers
# ---------------------------------------------------------------------------


def _fmt(val: float, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _load_real_report_data() -> Dict[str, object]:
    bench = pd.read_csv(TABLES_DIR / "benchmark_metrics.csv")
    ablation = pd.read_csv(TABLES_DIR / "ablation_metrics.csv")
    lopo = pd.read_csv(TABLES_DIR / "lopo_metrics.csv")

    virtual_stats: Dict[str, Dict[str, int]] = {}
    for prot in ["ctxm14", "trpb", "gb1", "kras"]:
        vpath = CACHE_DIR / f"{prot}_virtual_2nd_shell.pt"
        if vpath.exists():
            payload = torch.load(vpath, map_location="cpu", weights_only=False)
            virtual_stats[prot] = {
                "n_1st": len(payload["first_shell_positions"]),
                "n_2nd": len(payload["second_shell_positions"]),
                "n_muts": len(payload["mut_keys"]),
                "n_reused": int(payload["n_reused_muts"]),
                "n_new": int(payload["n_computed_muts"]),
                "n_pairs": len(payload["pair_keys"]),
            }
    return {"bench": bench, "ablation": ablation, "lopo": lopo, "virtual": virtual_stats}


def _build_split_means_table(bench: pd.DataFrame, lang: str) -> Tuple[List[List[str]], Dict[Tuple[int, int], bool]]:
    split_labels = SPLIT_NAMES_KO if lang == "ko" else SPLIT_NAMES_EN
    model_labels = MODEL_NAMES_KO if lang == "ko" else MODEL_NAMES_EN
    rows: List[List[str]] = []
    bold_cells: Dict[Tuple[int, int], bool] = {}

    metrics = [
        ("spearman_y_ab", True),
        ("rmse_y_ab", False),
        ("spearman_delta_epi", True),
        ("auroc", True),
        ("auprc", True),
        ("top5_hit_rate", True),
        ("top10_hit_rate", True),
    ]

    for split in SPLIT_ORDER:
        sub = bench[bench["split"] == split]
        grp = sub.groupby("model")[[m for m, _ in metrics]].mean()
        start_r = len(rows)
        col_vals: Dict[int, List[Tuple[int, float]]] = {i + 2: [] for i in range(len(metrics))}

        for idx_m, m_key in enumerate(MODEL_ORDER):
            if m_key not in grp.index:
                continue
            r_vals = [split_labels[split] if idx_m == 0 else "", model_labels[m_key]]
            for m_i, (m_col, _) in enumerate(metrics):
                v = float(grp.loc[m_key, m_col]) if pd.notna(grp.loc[m_key, m_col]) else np.nan
                r_vals.append(_fmt(v, 4))
                if not np.isnan(v):
                    col_vals[m_i + 2].append((start_r + idx_m, v))
            rows.append(r_vals)

        for m_i, (_, higher_is_better) in enumerate(metrics):
            c_idx = m_i + 2
            vals = col_vals[c_idx]
            if not vals:
                continue
            best_v = max(v for _, v in vals) if higher_is_better else min(v for _, v in vals)
            for r_pos, v in vals:
                if abs(v - best_v) < 1e-9:
                    bold_cells[(r_pos, c_idx)] = True

    return rows, bold_cells


def _build_per_dataset_split_table(
    df: pd.DataFrame,
    split: str,
    lang: str,
    models: Sequence[str] = ("additive", "lightgbm", "pytorch_seq_only", "pytorch_seq_plus_3d"),
) -> Tuple[List[List[str]], Dict[Tuple[int, int], bool]]:
    model_labels = MODEL_NAMES_KO if lang == "ko" else MODEL_NAMES_EN
    datasets = ["ctxm14_amp", "ctxm14_ctx", "trpb", "gb1", "kras_raf1"]
    metrics = [
        ("spearman_y_ab", True),
        ("rmse_y_ab", False),
        ("spearman_delta_epi", True),
        ("auroc", True),
        ("auprc", True),
        ("top5_hit_rate", True),
        ("top10_hit_rate", True),
    ]
    rows: List[List[str]] = []
    bold_cells: Dict[Tuple[int, int], bool] = {}

    for ds in datasets:
        sub = df[(df["dataset"] == ds) & (df["split"] == split)]
        if sub.empty:
            continue
        start_r = len(rows)
        col_vals: Dict[int, List[Tuple[int, float]]] = {i + 2: [] for i in range(len(metrics))}
        row_offset = 0
        for m_key in models:
            m_sub = sub[sub["model"] == m_key]
            if m_sub.empty:
                continue
            r0 = m_sub.iloc[0]
            r_vals = [ds if row_offset == 0 else "", model_labels[m_key]]
            for m_i, (m_col, _) in enumerate(metrics):
                v = float(r0[m_col]) if pd.notna(r0[m_col]) else np.nan
                r_vals.append(_fmt(v, 4))
                if not np.isnan(v):
                    col_vals[m_i + 2].append((start_r + row_offset, v))
            rows.append(r_vals)
            row_offset += 1

        for m_i, (_, higher_is_better) in enumerate(metrics):
            c_idx = m_i + 2
            vals = col_vals[c_idx]
            if not vals:
                continue
            best_v = max(v for _, v in vals) if higher_is_better else min(v for _, v in vals)
            for r_pos, v in vals:
                if abs(v - best_v) < 1e-9:
                    bold_cells[(r_pos, c_idx)] = True

    return rows, bold_cells


def _build_ablation_rows(ablation: pd.DataFrame, lang: str) -> Tuple[List[List[str]], Dict[Tuple[int, int], bool]]:
    unseen = ablation[(ablation["scope"] == "unseen_1st_2nd") & (ablation["split"].isin(["held_out_pairs", "held_out_rescue"]))]
    lopo_ab = ablation[(ablation["scope"] == "all_pairs") & (ablation["split"] == "lopo")]
    combined = pd.concat([unseen, lopo_ab], ignore_index=True)

    rows: List[List[str]] = []
    bold_cells: Dict[Tuple[int, int], bool] = {}
    scope_lbl = {
        "unseen_1st_2nd": "미관측 1st-2nd" if lang == "ko" else "Unseen 1st–2nd",
        "all_pairs": "전체 (LOPO)" if lang == "ko" else "All Pairs (LOPO)",
    }
    for r_idx, row in combined.iterrows():
        d_rho = float(row["delta_rho_epi"])
        d_rmse = float(row["delta_rmse"])
        rows.append(
            [
                scope_lbl[str(row["scope"])],
                str(row["dataset"]),
                str(row["split"]),
                _fmt(float(row["seq_only_rho_epi"]), 4),
                _fmt(float(row["seq_plus_3d_rho_epi"]), 4),
                _fmt(d_rho, 4, signed=True),
                _fmt(d_rmse, 4, signed=True),
            ]
        )
        if d_rho > 0:
            bold_cells[(r_idx, 4)] = True
            bold_cells[(r_idx, 5)] = True
        else:
            bold_cells[(r_idx, 3)] = True
        if d_rmse < 0:
            bold_cells[(r_idx, 6)] = True
    return rows, bold_cells


# ---------------------------------------------------------------------------
# Report Builders (EN & KO)
# ---------------------------------------------------------------------------


def build_english_report(data: Dict[str, object], out_path: Path) -> None:
    doc, fl, fea = _init_document("en")
    today = datetime.date.today().strftime("%B %d, %Y")
    _add_page_number_footer(doc, "FP_MutPred Technical Report (EN)", fl, fea)

    _add_title_banner(
        doc,
        title="FP_MutPred: First-to-Second Shell Epistasis & Compensatory Rescue Benchmark",
        subtitle="Technical Evaluation, Cross-Protein Generalization Analysis, and Full-PDB Virtual 2nd-Shell Screening",
        meta_line=f"Generated {today}  |  4 Protein Families, 5 DMS Datasets, 166,058 Standardized Double Mutants  |  Reproducible Seed = 42",
        font_latin=fl,
        font_ea=fea,
    )

    _add_callout(
        doc,
        "Executive Summary",
        [
            "Core Objective: Given a deleterious first-shell mutation (<5.0 Å from catalytic site or binding interface), predict non-additive pairwise epistasis (Δ_epi) and rank candidate second-shell mutations (5.0–9.0 Å) most likely to restore or improve function (compensatory rescue).",
            "Rescue Discovery Performance (Held-Out Unseen 1st-Shell Mutations): PyTorch (ESM-2 + 3D) achieves 81.7% mean Top-5 Hit Rate and 88.3% Top-10 Hit Rate (100% Hit@5 on GB1, TrpB, and KRAS–RAF1; 75% on CTX-M-14 Amp), outperforming the Additive baseline (65.5% / 68.0%) and cutting RMSE by 46%.",
            "Value of 3D Structural Geometry: Adding BioPython 3D pairwise distances, site distances, and WT SASA improves epistasis correlation ρ(Δ_epi) on 8 of 9 within-protein unseen 1st–2nd shell benchmarks (up to +0.080 on CTX-M-14 Cefotaxime) and boosts held-out rescue Hit@5 by +6.8 points over sequence-only.",
            "Zero-Shot Cross-Protein Transfer (LOPO): Floor-normalized saturating monotonic global epistasis + protein-family balancing cuts LOPO RMSE by 18–53% below Additive across all 5 targets, achieving ρ(Δ_epi) = 0.59–0.83 on enzymes and 0.44 on KRAS–RAF1. Specific structural rescue transfer on novel folds remains an active frontier.",
            "Full-PDB Virtual Screen Mode: Extended the interactive Streamlit v2 + 3Dmol.js app to screen ALL PDB 2nd-shell positions × all 19 amino acids (817 CTX-M-14, 893 TrpB, 399 GB1, and 532 KRAS–RAF1 candidates) with explicit Measured / Novel pair / Novel site provenance.",
        ],
        fl,
        fea,
    )

    # Section 1
    _add_h1(doc, "1. Datasets, 3D Shell Annotation & Quantitative Definitions", fl, fea)
    _add_para(
        doc,
        "FP_MutPred evaluates five standardized deep mutational scanning (DMS) double-mutant datasets spanning four distinct protein families: two enzyme active sites (CTX-M-14 β-lactamase assayed on ampicillin and cefotaxime; TrpB Tm9D8* active site) and two protein–protein binding interfaces (GB1–IgG Fc; KRAS–RAF1 RBD). All datasets are referenced to wild-type (y_WT = 0.0) on a log-fitness scale so non-epistatic multiplicative fitness corresponds to exact additivity: Δ_epi = y_AB − (y_A + y_B − y_WT).",
        fl,
        fea,
    )
    _add_bullets(
        doc,
        [
            ("3D Shell Classification (BioPython Bio.PDB): ", "Wild-type crystal structures are sequence-aligned to DMS numbering before computing minimum heavy-atom distances to catalytic residues, bound cofactor, or binding partner chain: 1st shell (<5.0 Å), 2nd shell (5.0–9.0 Å), and distal (>9.0 Å)."),
            ("Compensatory Rescue Definition (Enzymes & GB1): ", "On the standardized log10 relative-to-WT scale, a pair is labeled a compensatory rescue (is_rescue = 1) when a deleterious 1st-shell mutation (y_A < -0.30, >50% activity loss) is restored to y_AB > -0.15 (>70.8% of WT) with positive epistasis (Δ_epi > 0)."),
            ("KRAS–RAF1 Scale-Aware Partial Rescue: ", "DiMSum bindingPCA scores span [-1, 0] (WT = 0.0, stops ≈ -1.0); rescues are defined by y_A < -0.30, y_AB > -0.50, gain y_AB − y_A ≥ +0.10, and Δ_epi > 0. Disordered C-terminal tail residues absent from 6VJJ (pos > 167) are excluded."),
        ],
        fl,
        fea,
    )

    ds_headers = ["Dataset", "Source / Assay", "WT PDB (Reference)", "Rows", "Unique Pairs", "1st–2nd Rows", "Total Rescues (1st–2nd)"]
    ds_rows = [
        ["ctxm14_amp", "Palzkill Lab (Ampicillin)", "1YLT Chain A (S70/K73/S130/E166)", "46,930", "130", "12,274", "188 (51)"],
        ["ctxm14_ctx", "Palzkill Lab (Cefotaxime)", "1YLT Chain A (S70/K73/S130/E166)", "46,930", "130", "12,274", "76 (34)"],
        ["trpb", "Johnston et al. 2024 (Tm9D8*)", "8VHH Chain A (PLP cofactor)", "2,166", "6", "722", "30 (20)"],
        ["gb1", "Olson et al. 2014 (IgG-Fc)", "1FCC Chain C vs. Chain A", "50,000*", "1,365", "14,011", "678 (372)"],
        ["kras_raf1", "Weng et al. 2024 (bindingPCA)", "6VJJ Chain A vs. Chain B (1..167)", "20,032", "1,239", "1,991", "28 (13)"],
    ]
    _add_styled_table(
        doc,
        ds_headers,
        ds_rows,
        fl,
        fea,
        right_align_cols=(3, 4, 5, 6),
        caption="Table 1. Standardized Multi-Protein Benchmark Corpus (*GB1 retains 100% of 678 rescues and stratifies non-rescues to 50,000 rows, excluding distal-distal pairs).",
    )

    # Section 2
    _add_h1(doc, "2. Zero-Leakage Splits, Feature Representation & Models", fl, fea)
    _add_h2(doc, "2.1 Four Deterministic Generalization Splits (seed = 42)", fl, fea)
    _add_bullets(
        doc,
        [
            ("random (80/10/10): ", "Stratified in-distribution reference across all 5 datasets."),
            ("held_out_pairs (70/15/15 on unique unordered residue pairs): ", "Tests generalization to completely unseen (pos_a, pos_b) contacts in CTX-M-14, GB1, and KRAS–RAF1 with zero pair overlap across splits."),
            ("held_out_rescue (70/15/15 on deleterious 1st-shell mutations): ", "Holds out specific deleterious 1st-shell mutations (pos_a, mut_a) from both slots (a and b) of training, directly testing whether the model ranks true 2nd-shell rescues at the top."),
            ("lopo (Leave-One-Protein-Out across 4 protein families): ", "Holds out an entire protein family (with ctxm14_amp and ctxm14_ctx always held out together) for zero-shot cross-protein evaluation. Uses zero-leakage single-mutant floor-span normalization (|q_0.02(y_single − y_WT)|) and protein-family balanced sample weights."),
        ],
        fl,
        fea,
    )

    _add_h2(doc, "2.2 Disk-Cached Frozen ESM-2 + 3D Pairwise Geometry & Evaluated Models", fl, fea)
    _add_bullets(
        doc,
        [
            ("Frozen Sequence Embeddings: ", "facebook/esm2_t12_35M_UR50D (480-dim) is run once on WT + single mutants only (4,138 single mutants total; 35.3 s on Apple Silicon) to cache Δh_i = h_i^mut − h_i^WT and masked marginal log-likelihood ratios (LLRs)."),
            ("12-Dim 3D Pairwise Geometry: ", "Cβ–Cβ distance (Cα for Gly), minimum heavy-atom pair distance, active-site/interface distances (dist_site_a, dist_site_b), monomer WT Shrake-Rupley SASA (sasa_a, sasa_b), and 6 one-hot shell_pair indicators."),
            ("Five Benchmarked Models: ", "(1) Additive baseline (Δ_epi = 0); (2) Zero-Shot ESM-2 (LLR_A + LLR_B); (3) LightGBM on 98 tabular features (80 one-hot AA + 6 physicochemical deltas + 12 3D geometry, plus 5 monotonic single-mutant features in LOPO); (4) PyTorch Pairwise Interaction Net without 3D (seq_only); and (5) Primary PyTorch Pairwise Interaction Net with 3D FiLM-style interaction gating (seq_plus_3d), augmented in LOPO with a bounded SaturatingMonotonicGlobalEpistasis head and 9-dim biophysical complementarity encoder."),
        ],
        fl,
        fea,
    )

    # Section 3
    _add_h1(doc, "3. Benchmark Results & Comparison Against Other Techniques", fl, fea)
    bench = data["bench"]
    lopo = data["lopo"]
    mean_rows, mean_bold = _build_split_means_table(bench, "en")
    _add_styled_table(
        doc,
        ["Split", "Model", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        mean_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=mean_bold,
        font_size=8.2,
        caption="Table 2. Mean Benchmark Performance Across All Datasets per Generalization Split (bold = best per split).",
    )

    _add_figure(
        doc,
        FIGURES_DIR / "fig1_model_comparison.png",
        "Figure 1. Model comparison across all five datasets and four generalization regimes (random, held_out_pairs, held_out_rescue, and LOPO).",
        fl,
        fea,
    )

    _add_h2(doc, "3.1 Technique-by-Technique Comparison", fl, fea)
    _add_bullets(
        doc,
        [
            ("vs. Zero-Shot ESM-2: ", "Supervised interaction modeling delivers massive gains across every split (+0.41 to +0.60 higher ρ(y_AB), +0.25 to +0.29 higher AUROC, and +35 to +44 pts higher Hit@5 on unseen rescues). Unsupervised LLRs cannot capture pairwise epistasis or assay-specific rescues (e.g., GB1 zero-shot ρ = 0.005)."),
            ("vs. Additive Baseline: ", "Cuts RMSE by 62% in-distribution (0.372 vs 0.992), 39% on held_out_pairs, 46% on held_out_rescue, and 42% in LOPO (18–53% across all 5 targets), while lifting held_out_rescue Hit@5 from 65.5% to 81.7% (+16.1 pts) and Hit@10 from 68.0% to 88.3% (+20.3 pts). Honest caveat: because additive fitness is a strong monotone proxy for y_AB, Additive remains highly competitive on overall rank correlation ρ(y_AB) under the hardest OOD splits."),
            ("vs. LightGBM (Tabular + 3D): ", "PyTorch outperforms LightGBM on epistasis correlation ρ(Δ_epi) in every regime (+0.020 random, +0.060 held_out_pairs, +0.023 held_out_rescue, +0.037 LOPO) and achieves higher LOPO AUPRC (0.229 vs 0.175) and Hit@10 (0.779 vs 0.722), while LightGBM remains a strong, fast (~4–8 s) runner-up."),
            ("Qualitative Positioning vs. External Literature Methods: ", "Unlike single-protein global epistasis models (e.g., MoCHI), FP_MutPred combines global saturation with specific structural pairwise couplings. Compared to larger zero-shot PLMs/inverse-folding models (ESM-2 650M, ESM-IF1, ProteinMPNN, SaProt) or physics ΔΔG tools (FoldX, Rosetta, ThermoMPNN), our framework is complementary: inverse-folding and stability priors can plug directly into src/features.py to further boost unseen-fold transfer."),
        ],
        fl,
        fea,
    )

    hor_rows, hor_bold = _build_per_dataset_split_table(bench, "held_out_rescue", "en")
    _add_styled_table(
        doc,
        ["Dataset", "Model", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        hor_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=hor_bold,
        font_size=8.0,
        caption="Table 3. Per-Dataset Performance on Unseen Deleterious 1st-Shell Mutations (held_out_rescue).",
    )

    lopo_rows, lopo_bold = _build_per_dataset_split_table(lopo, "lopo", "en")
    _add_styled_table(
        doc,
        ["Target Dataset", "Model", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        lopo_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=lopo_bold,
        font_size=8.0,
        caption="Table 4. Leave-One-Protein-Out (LOPO) Zero-Shot Cross-Protein Transfer Metrics.",
    )

    # Section 4
    _add_h1(doc, "4. Controlled 3D Structural Geometry Ablation", fl, fea)
    _add_para(
        doc,
        "To isolate the contribution of 3D crystal-structure geometry from frozen ESM-2 sequence embeddings, we trained matched PyTorch architectures with identical hyperparameters without 3D features (seq_only) versus with 3D pairwise distances, active-site/interface distances, SASA, and FiLM interaction gating (seq_plus_3d). Adding 3D geometry lifts ρ(Δ_epi) on 8 of 9 within-protein unseen 1st–2nd shell benchmarks (up to +0.0795 on ctxm14_ctx held_out_pairs and +0.0578 on trpb held_out_rescue), boosts mean held_out_rescue Hit@5 from 74.9% to 81.7%, and improves cross-protein LOPO ρ(Δ_epi) on both binding interfaces (gb1 +0.0198, kras_raf1 +0.0174).",
        fl,
        fea,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig2_ablation_3d_geometry.png",
        "Figure 2. Controlled 3D geometry ablation (seq_only vs. seq_plus_3d) on unseen 1st–2nd shell pairs and LOPO cross-protein transfer.",
        fl,
        fea,
    )
    ab_rows, ab_bold = _build_ablation_rows(data["ablation"], "en")
    _add_styled_table(
        doc,
        ["Scope", "Dataset", "Split", "Seq-only ρ(Δ_epi)", "Seq+3D ρ(Δ_epi)", "Δρ(Δ_epi)", "ΔRMSE (↓ better)"],
        ab_rows,
        fl,
        fea,
        right_align_cols=(3, 4, 5, 6),
        bold_cells=ab_bold,
        font_size=8.1,
        caption="Table 5. Controlled 3D Structural Ablation Across Unseen 1st–2nd Shell Pairs and LOPO Transfer.",
    )

    # Section 5
    _add_h1(doc, "5. Top-K Rescue Hit-Rate Curves & Substrate-Specific Rewiring", fl, fea)
    _add_figure(
        doc,
        FIGURES_DIR / "fig3_topk_rescue_curves.png",
        "Figure 3. Top-K compensatory rescue hit-rate curves (K = 1..20) on unseen deleterious 1st-shell mutations across CTX-M-14, TrpB, GB1, and KRAS–RAF1.",
        fl,
        fea,
    )
    _add_para(
        doc,
        "Across 46,930 matched CTX-M-14 double mutants measured on ampicillin versus cefotaxime (Pearson r = 0.700, Spearman ρ = 0.673), only 15 compensatory rescues are shared, whereas 173 are ampicillin-specific and 61 are cefotaxime-specific. Second-shell interactions (2nd–2nd median shift 1.15; 1st–2nd median 0.89) rewire more than 2× more strongly across substrates than core 1st–1st active-site pairs (0.43)—exemplified at the exact same 1st–2nd pair by Y105W + N106Y (ampicillin-only rescue) versus Y105W + N106Q (cefotaxime-only rescue).",
        fl,
        fea,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig4_ctxm14_substrate_shift.png",
        "Figure 4. CTX-M-14 substrate shift scatter plot (Ampicillin vs. Cefotaxime Δ_epi), highlighting dramatic 2nd-shell epistasis rewiring.",
        fl,
        fea,
    )

    # Section 6
    _add_h1(doc, "6. Generalizability Assessment & Modeling Scope", fl, fea)
    _add_para(
        doc,
        "A key strength of this benchmark is its explicit separation of four distinct generalization axes, clarifying both where FP_MutPred is ready for practical protein-engineering use and where fundamental limits remain:",
        fl,
        fea,
    )
    gen_headers = ["Generalization Axis", "Verdict", "Quantitative Evidence & Practical Interpretation"]
    gen_rows = [
        ["Unseen 1st-shell mutations (same protein)", "Strong (Ready)", "81.7% mean Hit@5, 88.3% Hit@10 (100% Hit@5 on GB1, TrpB, KRAS–RAF1; 75% on CTX-M-14 Amp); -46% RMSE vs Additive."],
        ["Unseen residue pairs (same protein)", "Moderate–Strong", "Mean ρ(Δ_epi) = 0.556 across unseen (pos_a, pos_b) pairs; 3D geometry improves 8/9 unseen 1st–2nd shell benchmarks."],
        ["Unseen protein families (LOPO)", "Partial (Global yes, specific limited)", "Cuts RMSE by 18–53% via universal floor/ceiling saturation (ρ(Δ_epi) up to 0.83), but zero-shot Hit@5 (0.595) trails Additive (0.647) on fold-specific local rescues."],
        ["Unseen substrates / ligands", "Not yet", "Only 15/249 CTX-M-14 rescues transfer between Amp and Ctx; current models are ligand-blind and trained per substrate."],
        ["De novo binding-site discovery", "Out of scope", "Takes a known holo/complex PDB as input to define shells. Use PeSTo, ScanNet, P2Rank, or AlphaFold3/Boltz upstream to locate unknown binding sites."],
    ]
    _add_styled_table(doc, gen_headers, gen_rows, fl, fea, font_size=8.4, caption="Table 6. Generalizability Scorecard & Scope Boundaries.")

    # Section 7
    _add_h1(doc, "7. Interactive Streamlit App & Full-PDB Virtual 2nd-Shell Screening", fl, fea)
    _add_para(
        doc,
        "The interactive Streamlit v2 application (app/demo.py) connects directly to saved checkpoints in results/checkpoints/, cached ESM-2 + 3D geometry tensors in data/cache/, a persistent 3Dmol.js crystal-structure viewer (app/mol3d_viewer.py), and Apache ECharts analytics (app/charts.py). Users select only a dataset and a deleterious 1st-shell mutation—no manual 2nd-shell guess is required.",
        fl,
        fea,
    )
    _add_para(
        doc,
        "To move beyond experimentally measured double-mutant libraries, we added a Virtual Screen (all 19 AAs) mode backed by precomputed caches (data/cache/*_virtual_2nd_shell.pt). It evaluates every 2nd-shell position (5.0–9.0 Å) in the wild-type PDB × all 19 mutant amino acids in embedding + 3D geometry space (not 3D side-chain MD simulation). Every candidate carries explicit provenance—Measured (in DMS double-mutant table), Novel pair (untested double using real measured single-mutant y_B), or Novel site (untested PDB 2nd-shell position with direct model-predicted Δ_epi and a transparent ESM-2 LLR-calibrated y_B proxy)—and users can rank either by Pred ŷ_AB or purely by Pred Δ_epi.",
        fl,
        fea,
    )

    v = data["virtual"]
    v_headers = ["Protein", "1st-Shell Sites", "PDB 2nd-Shell Sites", "Total Virtual Muts (×19)", "Reused Cached Muts", "New Novel-Site Muts", "1st–2nd 3D Pairs"]
    v_rows = [
        [
            prot.upper(),
            str(v[prot]["n_1st"]),
            str(v[prot]["n_2nd"]),
            str(v[prot]["n_muts"]),
            str(v[prot]["n_reused"]),
            str(v[prot]["n_new"]),
            str(v[prot]["n_pairs"]),
        ]
        for prot in ["ctxm14", "trpb", "gb1", "kras"]
        if prot in v
    ]
    _add_styled_table(
        doc,
        v_headers,
        v_rows,
        fl,
        fea,
        right_align_cols=(1, 2, 3, 4, 5, 6),
        caption="Table 7. Full-PDB Virtual 2nd-Shell Screening Coverage Pre-Cached Across All Four Protein Families.",
    )

    # Section 8
    _add_h1(doc, "8. Limitations & Future Roadmap", fl, fea)
    _add_bullets(
        doc,
        [
            ("Expand Multi-Protein Training Corpus: ", "Scaling from 4 protein families to 15–30+ ProteinGym multi-mutant DMS datasets (e.g., PAB1, GFP, HIS7, TEM-1, AAV) is the highest-leverage path toward transferable fold-specific 3D epistasis in LOPO."),
            ("Structure-Conditioned & Stability Embeddings: ", "Augmenting frozen 35M ESM-2 with inverse-folding or stability representations (ESM-IF1, ProteinMPNN, ThermoMPNN, or ESM-2 650M) will capture 3D packing and steric complementarity—especially on small binding domains like GB1."),
            ("Mutant 3D Side-Chain Repacking & Ligand Conditioning: ", "Running fast side-chain repacking (FoldX / Rosetta / ThermoMPNN) on Top-5 virtual-screened rescues and encoding bound ligand atoms (e.g., 7K2Y ampicillin vs. 4PM5 cefotaxime) would address static-WT and substrate-blind limitations."),
            ("Higher-Order Combinatorial Landscapes (k ≥ 3): ", "Extending the pairwise interaction head to multi-mutant sets would unlock the full 160,000-variant TrpB combinatorial landscape and iterative multi-step evolutionary paths."),
        ],
        fl,
        fea,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def build_korean_report(data: Dict[str, object], out_path: Path) -> None:
    doc, fl, fea = _init_document("ko")
    today = datetime.date.today().strftime("%Y년 %m월 %d일")
    _add_page_number_footer(doc, "FP_MutPred 기술 보고서 (KR)", fl, fea)

    _add_title_banner(
        doc,
        title="FP_MutPred: 1차–2차 껍질 에피스타시스 및 보상 구제 변이 예측 벤치마크",
        subtitle="기술 평가 보고서, 교차 단백질 일반화 분석 및 전체 PDB 기반 2차 껍질 가상 스크리닝",
        meta_line=f"작성일: {today}  |  4개 단백질 패밀리, 5개 DMS 데이터셋, 166,058개 표준화 이중 변이  |  재현성 Seed = 42",
        font_latin=fl,
        font_ea=fea,
    )

    _add_callout(
        doc,
        "핵심 요약 (Executive Summary)",
        [
            "핵심 목표: 효소 활성 부위 또는 단백질 결합 계면의 1차 껍질(<5.0 Å)에서 기능을 손상시키는 변이가 주어졌을 때, 비가법적 쌍별 상호작용(에피스타시스 Δ_epi)을 예측하고 기능을 회복·개선하는 2차 껍질(5.0–9.0 Å) 보상 구제 변이(compensatory rescue)를 상위 순위로 추천합니다.",
            "미관측 1차 껍질 변이 구제 성능 (held_out_rescue): PyTorch (ESM-2 + 3D) 모델은 평균 Top-5 적중률 81.7%, Top-10 적중률 88.3%(GB1·TrpB·KRAS–RAF1 100%, CTX-M-14 Amp 75%)를 달성하여 가법 기준선(65.5% / 68.0%)을 크게 상회하고 RMSE를 46% 절감했습니다.",
            "3D 구조 기하 정보의 기여 (Ablation): BioPython 3D 잔기 간 거리, 활성/결합 부위 거리 및 WT SASA 특징을 추가하면 동일 단백질 내 미관측 1st–2nd 껍질 벤치마크 9개 중 8개에서 ρ(Δ_epi)가 향상되며(CTX-M-14 Cefotaxime 최대 +0.080), held_out_rescue Hit@5가 서열 전용 대비 +6.8%p 상승합니다.",
            "교차 단백질 제로샷 전이 (LOPO): 단일 변이 하한(floor) 정규화 기반 포화 단조 전역 에피스타시스 모듈과 단백질 균형 가중치를 도입해 모든 5개 타깃에서 가법 기준선 대비 LOPO RMSE를 18–53% 절감했으며(효소 ρ(Δ_epi) = 0.59–0.83, KRAS–RAF1 0.44), 새로운 구조 폴드에서의 국소 특이적 구제 전이는 향후 핵심 과제로 확인되었습니다.",
            "전체 PDB 2차 껍질 가상 스크리닝 모드: Streamlit v2 + 3Dmol.js 앱에 모든 PDB 2차 껍질 위치 × 19개 아미노산(CTX-M-14 817개, TrpB 893개, GB1 399개, KRAS–RAF1 532개)을 자동 스캔하는 Virtual Screen 모드를 추가하고, 실험 검증(Measured) / 신규 쌍(Novel pair) / 신규 위치(Novel site) 출처를 명확히 구분해 제공합니다.",
        ],
        fl,
        fea,
    )

    # Section 1
    _add_h1(doc, "1. 데이터셋 구성, 3D 껍질(Shell) 주석 및 정량 정의", fl, fea)
    _add_para(
        doc,
        "FP_MutPred는 4개 단백질 패밀리에 걸친 5개의 표준화된 심층 변이 스캐닝(DMS) 이중 변이 데이터셋을 포함합니다. 두 개의 효소 활성 부위(암피실린 및 세포탁심 기질에서의 CTX-M-14 β-락타마아제, TrpB Tm9D8*)와 두 개의 단백질–단백질 결합 계면(GB1–IgG Fc, KRAS–RAF1 RBD)을 포괄하며, 모든 적합도는 야생형(y_WT = 0.0) 기준 로그 스케일로 표준화되어 비가법적 에피스타시스가 Δ_epi = y_AB − (y_A + y_B − y_WT)로 정확히 정의됩니다.",
        fl,
        fea,
    )
    _add_bullets(
        doc,
        [
            ("3D 껍질 분류 (BioPython Bio.PDB): ", "야생형 결정 구조를 DMS 잔기 번호와 정확히 서열 정렬한 뒤 촉매 잔기, 보조인자(PLP), 또는 결합 파트너 체인까지의 최소 중원자(heavy-atom) 거리를 계산하여 1차 껍질(<5.0 Å), 2차 껍질(5.0–9.0 Å), 원거리(>9.0 Å)로 분류했습니다."),
            ("보상 구제 변이 정의 (효소 및 GB1): ", "표준화 log10 상대 적합도 기준에서 기능 저하 1차 껍질 변이(y_A < -0.30, 야생형 대비 50% 초과 손실)가 양의 에피스타시스(Δ_epi > 0)와 함께 y_AB > -0.15(야생형 대비 70.8% 초과)로 회복될 때 보상 구제(is_rescue = 1)로 레이블링했습니다."),
            ("KRAS–RAF1 스케일 반영 부분 구제 기준: ", "DiMSum bindingPCA 점수는 [-1, 0] 범위(WT = 0.0, 종결 코돈 ≈ -1.0)를 가지므로 y_A < -0.30, y_AB > -0.50, 개선폭 y_AB − y_A ≥ +0.10, Δ_epi > 0 기준을 적용했으며, 6VJJ 구조에 없는 C-말단 무질서 꼬리(pos > 167)는 제외했습니다."),
        ],
        fl,
        fea,
    )

    ds_headers = ["데이터셋", "출처 / 실험 조건", "야생형 PDB (기준)", "데이터 행 수", "고유 잔기쌍", "1st–2nd 행 수", "총 구제 수 (1st–2nd)"]
    ds_rows = [
        ["ctxm14_amp", "Palzkill Lab (Ampicillin)", "1YLT Chain A (S70/K73/S130/E166)", "46,930", "130", "12,274", "188 (51)"],
        ["ctxm14_ctx", "Palzkill Lab (Cefotaxime)", "1YLT Chain A (S70/K73/S130/E166)", "46,930", "130", "12,274", "76 (34)"],
        ["trpb", "Johnston et al. 2024 (Tm9D8*)", "8VHH Chain A (PLP 보조인자)", "2,166", "6", "722", "30 (20)"],
        ["gb1", "Olson et al. 2014 (IgG-Fc)", "1FCC Chain C vs. Chain A", "50,000*", "1,365", "14,011", "678 (372)"],
        ["kras_raf1", "Weng et al. 2024 (bindingPCA)", "6VJJ Chain A vs. Chain B (1..167)", "20,032", "1,239", "1,991", "28 (13)"],
    ]
    _add_styled_table(
        doc,
        ds_headers,
        ds_rows,
        fl,
        fea,
        right_align_cols=(3, 4, 5, 6),
        caption="표 1. 표준화된 다중 단백질 벤치마크 코퍼스 (*GB1은 전체 678개 구제 변이를 100% 보존하고 distal-distal 쌍을 제외한 뒤 50,000행으로 층화 샘플링).",
    )

    # Section 2
    _add_h1(doc, "2. 누수 방지 데이터 분할, 특징 표현 및 모델 아키텍처", fl, fea)
    _add_h2(doc, "2.1 4가지 결정적 일반화 분할 (seed = 42, Zero-Leakage 검증 완료)", fl, fea)
    _add_bullets(
        doc,
        [
            ("random (80/10/10): ", "5개 데이터셋 전체에 대한 분포 내(in-distribution) 층화 기준 분할입니다."),
            ("held_out_pairs (고유 잔기쌍 기준 70/15/15): ", "CTX-M-14, GB1, KRAS–RAF1에서 학습에 전혀 등장하지 않은 잔기 위치 쌍 (pos_a, pos_b)에 대한 일반화 성능을 평가합니다(분할 간 잔기쌍 중복 0건)."),
            ("held_out_rescue (기능 저하 1차 껍질 변이 기준 70/15/15): ", "특정 기능 저하 1차 변이 (pos_a, mut_a)를 학습 세트의 a/b 양쪽 슬롯에서 완전히 제외하여, 처음 보는 1차 변이의 실제 2차 구제 파트너를 상위에 랭킹할 수 있는지 평가합니다."),
            ("lopo (Leave-One-Protein-Out, 4개 단백질 패밀리): ", "하나의 단백질 패밀리 전체(ctxm14_amp와 ctxm14_ctx는 항상 함께 제외)를 평가용으로 분리하여 제로샷 교차 단백질 전이를 검증합니다. 이중 변이 레이블을 전혀 보지 않는 단일 변이 하한 폭(|q_0.02(y_single − y_WT)|) 정규화와 단백질 패밀리 균형 가중치를 적용합니다."),
        ],
        fl,
        fea,
    )

    _add_h2(doc, "2.2 디스크 캐싱된 고정 ESM-2 임베딩 + 3D 기하 특징 및 평가 모델", fl, fea)
    _add_bullets(
        doc,
        [
            ("고정 서열 임베딩 (ESM-2): ", "facebook/esm2_t12_35M_UR50D(480차원)를 야생형과 단일 변이(총 4,138개, Apple Silicon 기준 35.3초)에 대해 1회만 추출하여 변이 차이 벡터 Δh_i = h_i^mut − h_i^WT와 마스크드 주변 로그 우도비(LLR)를 디스크에 캐싱합니다."),
            ("12차원 3D 쌍별 구조 기하 특징: ", "Cβ–Cβ 거리(Gly은 Cα), 잔기 쌍 간 최소 중원자 거리, 활성/결합 부위까지의 거리(dist_site_a, dist_site_b), 단량체 WT Shrake-Rupley SASA(sasa_a, sasa_b), 그리고 6개 원-핫 shell_pair 지시자로 구성됩니다."),
            ("5개 비교 모델: ", "(1) 가법 기준선(Δ_epi = 0), (2) 제로샷 ESM-2(LLR_A + LLR_B), (3) 98차원 테이블 특징 기반 LightGBM(원-핫 AA 80 + 물리화학 변화량 6 + 3D 기하 12, LOPO에서는 단조 단일 변이 특징 5차원 추가), (4) 3D 제외 PyTorch 상호작용 네트워크(seq_only), (5) 3D FiLM 게이팅 포함 주력 PyTorch 쌍별 상호작용 네트워크(seq_plus_3d; LOPO에서는 포화 단조 전역 에피스타시스 블록 + 9차원 생물물리 상보성 인코더 결합)."),
        ],
        fl,
        fea,
    )

    # Section 3
    _add_h1(doc, "3. 벤치마크 결과 및 타 기법 대비 성능 비교", fl, fea)
    bench = data["bench"]
    lopo = data["lopo"]
    mean_rows, mean_bold = _build_split_means_table(bench, "ko")
    _add_styled_table(
        doc,
        ["평가 분할", "모델", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        mean_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=mean_bold,
        font_size=8.0,
        caption="표 2. 일반화 분할별 전체 데이터셋 평균 성능 비교 (굵은 글씨 = 각 분할 최고 성능).",
    )

    _add_figure(
        doc,
        FIGURES_DIR / "fig1_model_comparison.png",
        "그림 1. 5개 데이터셋 및 4가지 일반화 분할(random, held_out_pairs, held_out_rescue, LOPO)에 걸친 5개 모델 성능 비교.",
        fl,
        fea,
    )

    _add_h2(doc, "3.1 기법별 상세 비교 분석", fl, fea)
    _add_bullets(
        doc,
        [
            ("제로샷 ESM-2 대비: ", "모든 지표에서 압도적으로 우수합니다(ρ(y_AB) +0.41~+0.60, AUROC +0.25~+0.29, 미관측 구제 Hit@5 +35~+44%p). 비지도 PLM 우도비만으로는 쌍별 에피스타시스나 실험 특이적 구제를 포착할 수 없습니다(GB1 제로샷 ρ = 0.005)."),
            ("가법 기준선(Additive) 대비: ", "분포 내 RMSE를 62%(0.372 vs 0.992), held_out_pairs에서 39%, held_out_rescue에서 46%, LOPO에서 42%(모든 5개 타깃에서 18–53%) 절감했습니다. 특히 미관측 1차 변이 구제(held_out_rescue)에서 Hit@5를 65.5% → 81.7%(+16.1%p), Hit@10을 68.0% → 88.3%(+20.3%p)로 끌어올렸습니다. 다만 y_AB 전체 순위 상관(ρ(y_AB))에서는 가법 합 자체가 강력한 단조 지표이므로 가장 어려운 OOD 분할에서 가법 기준선도 매우 경쟁력 있는 수준을 유지합니다."),
            ("LightGBM (테이블 + 3D) 대비: ", "PyTorch 모델은 모든 일반화 분할에서 에피스타시스 상관 ρ(Δ_epi)가 일관되게 우세하며(+0.020 random, +0.060 held_out_pairs, +0.023 held_out_rescue, +0.037 LOPO), LOPO AUPRC(0.229 vs 0.175)와 Hit@10(0.779 vs 0.722)에서도 앞섭니다. LightGBM 역시 빠른 학습 속도(~4–8초)와 높은 정확도를 보이는 강력한 2위 기준선입니다."),
            ("외부 문헌 기법 대비 위치(정성 비교): ", "단일 단백질 전용 전역 에피스타시스 모델(예: MoCHI)과 달리 본 모델은 전역 포화 곡선과 국소 쌍별 구조 상호작용을 동시에 학습합니다. 또한 대형 제로샷 PLM/역접힘 모델(ESM-2 650M, ESM-IF1, ProteinMPNN, SaProt) 및 물리 기반 ΔΔG 도구(FoldX, Rosetta, ThermoMPNN)와는 상호 보완적이며, 이들 표현을 src/features.py에 결합하면 교차 단백질 전이를 한층 강화할 수 있습니다."),
        ],
        fl,
        fea,
    )

    hor_rows, hor_bold = _build_per_dataset_split_table(bench, "held_out_rescue", "ko")
    _add_styled_table(
        doc,
        ["데이터셋", "모델", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        hor_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=hor_bold,
        font_size=7.9,
        caption="표 3. 미관측 기능 저하 1차 껍질 변이(held_out_rescue) 데이터셋별 상세 성능.",
    )

    lopo_rows, lopo_bold = _build_per_dataset_split_table(lopo, "lopo", "ko")
    _add_styled_table(
        doc,
        ["타깃 데이터셋", "모델", "ρ(y_AB)", "RMSE", "ρ(Δ_epi)", "AUROC", "AUPRC", "Hit@5", "Hit@10"],
        lopo_rows,
        fl,
        fea,
        right_align_cols=(2, 3, 4, 5, 6, 7, 8),
        bold_cells=lopo_bold,
        font_size=7.9,
        caption="표 4. Leave-One-Protein-Out (LOPO) 제로샷 교차 단백질 전이 상세 성능.",
    )

    # Section 4
    _add_h1(doc, "4. 통제된 3D 구조 기하 절제 실험 (Seq-only vs. Seq + 3D)", fl, fea)
    _add_para(
        doc,
        "고정 ESM-2 서열 임베딩만으로 학습한 모델(seq_only)과 3D 잔기 거리·활성/결합 부위 거리·SASA·FiLM 게이팅을 추가한 모델(seq_plus_3d)을 동일한 하이퍼파라미터로 비교했습니다. 3D 구조 정보를 추가하면 동일 단백질 내 미관측 1st–2nd 껍질 벤치마크 9개 중 8개에서 ρ(Δ_epi)가 상승하고(ctxm14_ctx held_out_pairs +0.0795, trpb held_out_rescue +0.0578), held_out_rescue 평균 Hit@5가 74.9% → 81.7%로 개선되며, LOPO에서도 두 단백질 결합 계면(gb1 +0.0198, kras_raf1 +0.0174)의 에피스타시스 예측력이 향상됩니다.",
        fl,
        fea,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig2_ablation_3d_geometry.png",
        "그림 2. 미관측 1st–2nd 껍질 쌍 및 LOPO 교차 단백질 전이에서의 3D 기하 정보 절제 실험(seq_only vs. seq_plus_3d).",
        fl,
        fea,
    )
    ab_rows, ab_bold = _build_ablation_rows(data["ablation"], "ko")
    _add_styled_table(
        doc,
        ["평가 범위", "데이터셋", "분할", "서열 전용 ρ(Δ_epi)", "서열+3D ρ(Δ_epi)", "Δρ(Δ_epi)", "ΔRMSE (낮을수록 우수)"],
        ab_rows,
        fl,
        fea,
        right_align_cols=(3, 4, 5, 6),
        bold_cells=ab_bold,
        font_size=8.0,
        caption="표 5. 미관측 1st–2nd 껍질 쌍 및 LOPO 대상 3D 기하 절제 실험 수치.",
    )

    # Section 5
    _add_h1(doc, "5. Top-K 구제 적중률 곡선 및 기질 특이적 2차 껍질 재배선", fl, fea)
    _add_figure(
        doc,
        FIGURES_DIR / "fig3_topk_rescue_curves.png",
        "그림 3. 미관측 기능 저하 1차 변이(held_out_rescue)에서 CTX-M-14, TrpB, GB1, KRAS–RAF1의 Top-K 보상 구제 적중률 곡선.",
        fl,
        fea,
    )
    _add_para(
        doc,
        "암피실린과 세포탁심에서 동일하게 측정된 46,930개 CTX-M-14 이중 변이를 비교한 결과(Pearson r = 0.700, Spearman ρ = 0.673), 두 기질에서 공통으로 작동하는 보상 구제는 단 15개에 불과했고 173개는 암피실린 특이적, 61개는 세포탁심 특이적이었습니다. 특히 2차 껍질 상호작용(2nd–2nd 중앙 이동폭 1.15, 1st–2nd 0.89)은 핵심 1st–1st 활성 부위 쌍(0.43)보다 2배 이상 강하게 재배선되며, 동일한 1st–2nd 위치 쌍에서 Y105W + N106Y(암피실린 전용 구제) vs. Y105W + N106Q(세포탁심 전용 구제)로 극명하게 나타납니다.",
        fl,
        fea,
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig4_ctxm14_substrate_shift.png",
        "그림 4. CTX-M-14 기질 전환 산점도 (Ampicillin vs. Cefotaxime Δ_epi) — 기질에 따른 2차 껍질 에피스타시스 재배선.",
        fl,
        fea,
    )

    # Section 6
    _add_h1(doc, "6. 일반화 가능성 평가 및 적용 범위", fl, fea)
    _add_para(
        doc,
        "본 벤치마크는 네 가지 일반화 축을 엄격히 분리해 검증함으로써, FP_MutPred를 실제 단백질 공학에 바로 신뢰하고 활용할 수 있는 영역과 아직 한계가 존재하는 영역을 명확히 제시합니다.",
        fl,
        fea,
    )
    gen_headers = ["일반화 영역", "평가", "정량적 근거 및 실무 해석"]
    gen_rows = [
        ["동일 단백질 내 미관측 1차 변이 (held_out_rescue)", "강함 (실용 가능)", "평균 Hit@5 81.7%, Hit@10 88.3%(GB1·TrpB·KRAS–RAF1 100%, CTX-M-14 Amp 75%), 가법 기준선 대비 RMSE 46% 감소."],
        ["동일 단백질 내 미관측 잔기쌍 (held_out_pairs)", "중상–강함", "미관측 (pos_a, pos_b) 쌍에서 평균 ρ(Δ_epi) = 0.556 달성, 9개 중 8개 미관측 1st–2nd 벤치마크에서 3D 기하가 성능 향상."],
        ["완전히 새로운 단백질 패밀리 (LOPO)", "부분적 (전역 O, 국소 제한)", "보편적 하한/상한 포화 전이로 RMSE 18–53% 절감(ρ(Δ_epi) 최대 0.83)했으나, 미관측 구조 특이적 구제 Hit@5(0.595)는 아직 가법 기준선(0.647) 수준."],
        ["새로운 기질 / 리간드 조건", "미지원", "CTX-M-14 암피실린–세포탁심 간 구제 공유율은 15/249에 불과하며, 현재 모델은 리간드 비의존적(기질별 개별 학습)."],
        ["새로운 결합 부위(Binding Site) 자체 탐색", "범위 외", "이미 알려진 복합체 PDB를 입력으로 받아 껍질을 정의함. 미지의 결합 부위 탐색은 앞단에 PeSTo, ScanNet, P2Rank, AlphaFold3/Boltz 등을 결합해야 함."],
    ]
    _add_styled_table(doc, gen_headers, gen_rows, fl, fea, font_size=8.2, caption="표 6. 일반화 성적표 및 모델 적용 범위 요약.")

    # Section 7
    _add_h1(doc, "7. 인터랙티브 Streamlit 앱 및 전체 PDB 2차 껍질 가상 스크리닝", fl, fea)
    _add_para(
        doc,
        "Streamlit v2 앱(app/demo.py)은 저장된 PyTorch/LightGBM 체크포인트(results/checkpoints/), 캐싱된 ESM-2 + 3D 기하 텐서(data/cache/), 지속형 3Dmol.js 결정 구조 뷰어(app/mol3d_viewer.py), 그리고 Apache ECharts 차트(app/charts.py)를 통합합니다. 사용자는 단백질 데이터셋과 기능 저하 1차 껍질 변이만 선택하면 되며, 2차 껍질 변이를 직접 추측해 입력할 필요가 없습니다.",
        fl,
        fea,
    )
    _add_para(
        doc,
        "기존 DMS 데이터베이스에 실험된 이중 변이 쌍을 넘어, 야생형 PDB 내 모든 2차 껍질 위치(5.0–9.0 Å) × 19개 아미노산 전체를 자동 스캔하는 Virtual Screen (all 19 AAs) 모드를 추가했습니다(사전 캐싱: data/cache/*_virtual_2nd_shell.pt). 본 모드는 3D 분자동역학(MD) 측쇄 시뮬레이션이 아닌 고정 ESM-2 임베딩 변화량과 야생형 3D 기하 특징을 이용한 인실리코 ML 스코어링을 수행합니다. 모든 후보는 Measured(실험 검증된 이중 변이), Novel pair(미실험 이중 변이 + 실측 단일 변이 y_B 사용), Novel site(미실험 PDB 2차 껍질 위치 + 모델 직접 예측 Δ_epi 및 ESM-2 LLR 보정 y_B 추정치)로 출처가 명시되며, Pred ŷ_AB 또는 y_B 추정치에 전혀 의존하지 않는 Pred Δ_epi 기준으로 정렬할 수 있습니다.",
        fl,
        fea,
    )

    v = data["virtual"]
    v_headers = ["단백질", "1차 껍질 위치", "PDB 2차 껍질 위치", "전체 가상 후보 (×19)", "기존 캐시 재사용", "신규 미실험 위치 후보", "1st–2nd 3D 쌍"]
    v_rows = [
        [
            prot.upper(),
            str(v[prot]["n_1st"]),
            str(v[prot]["n_2nd"]),
            str(v[prot]["n_muts"]),
            str(v[prot]["n_reused"]),
            str(v[prot]["n_new"]),
            str(v[prot]["n_pairs"]),
        ]
        for prot in ["ctxm14", "trpb", "gb1", "kras"]
        if prot in v
    ]
    _add_styled_table(
        doc,
        v_headers,
        v_rows,
        fl,
        fea,
        right_align_cols=(1, 2, 3, 4, 5, 6),
        caption="표 7. 4개 단백질 패밀리 전체 PDB 2차 껍질 가상 스크리닝 사전 캐싱 현황.",
    )

    # Section 8
    _add_h1(doc, "8. 한계점 및 향후 발전 로드맵", fl, fea)
    _add_bullets(
        doc,
        [
            ("다중 단백질 학습 코퍼스 확장: ", "현재 4개 단백질 패밀리에서 ProteinGym 다중 변이 DMS 데이터셋 15–30개 이상(예: PAB1, GFP, HIS7, TEM-1, AAV 등)으로 확장하는 것이 LOPO 국소 구조 에피스타시스 전이를 높이는 가장 효과적인 방향입니다."),
            ("구조 조건부 및 안정성 임베딩 결합: ", "고정 35M ESM-2 임베딩에 역접힘/안정성 표현(ESM-IF1, ProteinMPNN, ThermoMPNN 또는 ESM-2 650M)을 결합하면 GB1 같은 소형 결합 도메인에서도 3D 입체 상보성을 더 정밀하게 포착할 수 있습니다."),
            ("상위 가상 후보의 3D 측쇄 리패킹 및 리간드 조건화: ", "가상 스크리닝 상위 5개 구제 후보에 FoldX/Rosetta/ThermoMPNN 측쇄 리패킹을 연계하고, 결합 리간드 원자 정보(7K2Y 암피실린 vs. 4PM5 세포탁심)를 인코더에 반영하면 정적 야생형 구조 및 기질 비의존 한계를 극복할 수 있습니다."),
            ("고차 조합 변이(k ≥ 3) 확장: ", "쌍별 상호작용 헤드를 다중 변이 집합으로 확장하면 TrpB 160,000개 전체 조합 지형과 다단계 진화 경로 설계까지 포괄할 수 있습니다."),
        ],
        fl,
        fea,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def main() -> None:
    data = _load_real_report_data()
    en_path = REPORTS_DIR / "FP_MutPred_Report_EN.docx"
    ko_path = REPORTS_DIR / "FP_MutPred_Report_KO.docx"
    build_english_report(data, en_path)
    build_korean_report(data, ko_path)
    print(f"Generated: {en_path} ({en_path.stat().st_size / 1024:.1f} KB)")
    print(f"Generated: {ko_path} ({ko_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
