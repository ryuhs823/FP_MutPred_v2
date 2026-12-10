"""Persistent 3Dmol.js Custom Component v2 viewer for simultaneous residue inspection.

Registers a single ``st.components.v2.component`` at module import time so the
WebGL crystal-structure model loads once per PDB file and updates residue
highlights, coloring modes, rich per-site hover tables, pocket surfaces,
labels, and multi-candidate distance cylinders in place without reloading the
model or resetting the camera.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from Bio.PDB import PDBParser

from src.data_utils import CTXM14_CATALYTIC_POSITIONS, TAU_DEL
from src.splits import DATASET_TO_PROTEIN

_SUBSTRATE_CLASS_COLORS: Dict[str, str] = {
    "Shared (Amp + Ctx)": "#00E676",
    "Amp-only": "#29B6F6",
    "Ctx-only": "#FF7043",
    "Non-rescue": "#90A4AE",
}

_SOURCE_CLASS_COLORS: Dict[str, str] = {
    "Measured": "#22C55E",
    "Novel pair": "#38BDF8",
    "Novel site": "#C084FC",
}

_EPI_RAMP_RGB: List[Tuple[int, int, int]] = [
    (59, 82, 139),    # low delta_epi (indigo-slate)
    (33, 145, 140),   # mid-low (teal)
    (94, 201, 98),    # mid-high (emerald)
    (253, 231, 37),   # high delta_epi (bright gold)
]

ADVANTAGE_EPI_THRESHOLD = 0.05
ADVANTAGE_GAIN_THRESHOLD = 0.05


def _interp_epi_hex(value: float, vmin: float, vmax: float) -> str:
    """Map a scalar predicted delta_epi value onto a Viridis-inspired hex color."""
    if vmax <= vmin + 1e-9:
        r, g, b = _EPI_RAMP_RGB[2]
        return f"#{r:02X}{g:02X}{b:02X}"
    t = max(0.0, min(1.0, (float(value) - float(vmin)) / (float(vmax) - float(vmin))))
    scaled = t * (len(_EPI_RAMP_RGB) - 1)
    lo = int(scaled)
    hi = min(len(_EPI_RAMP_RGB) - 1, lo + 1)
    frac = scaled - lo
    r = int(round(_EPI_RAMP_RGB[lo][0] * (1.0 - frac) + _EPI_RAMP_RGB[hi][0] * frac))
    g = int(round(_EPI_RAMP_RGB[lo][1] * (1.0 - frac) + _EPI_RAMP_RGB[hi][1] * frac))
    b = int(round(_EPI_RAMP_RGB[lo][2] * (1.0 - frac) + _EPI_RAMP_RGB[hi][2] * frac))
    return f"#{r:02X}{g:02X}{b:02X}"


def summarize_second_shell_sites(
    ranked_df: pd.DataFrame,
    rank_by: str = "pred_y_ab",
) -> pd.DataFrame:
    """Aggregate all ranked 2nd-shell mutations into one summary row per unique residue position.

    Each row reports the best predicted mutation, count of advantageous substitutions
    (positive epistasis ``pred_delta_epi > 0.05`` or predicted fitness gain over ``y_a``),
    compact preview of beneficial mutant amino acids, status (Measured / Novel pair / Novel site),
    and structural distances.
    """
    if ranked_df.empty:
        return pd.DataFrame()

    sort_col = "pred_delta_epi" if rank_by == "pred_delta_epi" else "pred_y_ab"
    has_status = "pair_status" in ranked_df.columns
    rows: List[Dict[str, Any]] = []
    for pos_b, grp in ranked_df.groupby("pos_b", sort=False):
        g = grp.sort_values(sort_col, ascending=False, kind="mergesort").reset_index(drop=True)
        best = g.iloc[0]
        y_a_val = float(best["y_a"])
        gain_series = g["pred_y_ab"] - y_a_val
        adv_mask = (g["pred_delta_epi"] > ADVANTAGE_EPI_THRESHOLD) | (gain_series > ADVANTAGE_GAIN_THRESHOLD)
        adv_g = g[adv_mask]

        if not adv_g.empty:
            top_aas = [str(aa) for aa in adv_g["mut_b"].tolist()[:6]]
            extra = len(adv_g) - len(top_aas)
            adv_preview = ", ".join(top_aas) + (f" (+{extra})" if extra > 0 else "")
        else:
            adv_preview = "—"

        if has_status:
            best_status = str(best["pair_status"])
            n_novel = int((g["pair_status"].astype(str) != "Measured").sum())
            site_status = best_status
        else:
            site_status = "Measured"
            n_novel = 0

        exp_valid = g["exp_y_ab"].dropna()
        best_exp_y_ab = float(exp_valid.max()) if len(exp_valid) > 0 else np.nan

        rows.append(
            {
                "pos_b": int(pos_b),
                "wt_b": str(best["wt_b"]),
                "site_label": f"{best['wt_b']}{int(pos_b)}",
                "site_status": site_status,
                "best_mut": str(best["rescue_mut"]),
                "best_mut_rank": int(best["rank"]),
                "best_pred_delta_epi": float(g["pred_delta_epi"].max()),
                "best_mut_pred_delta_epi": float(best["pred_delta_epi"]),
                "best_pred_y_ab": float(best["pred_y_ab"]),
                "best_gain_vs_ya": float(best["pred_y_ab"] - y_a_val),
                "y_a": y_a_val,
                "n_advantageous": int(adv_mask.sum()),
                "n_tested": int(len(g)),
                "n_novel": n_novel,
                "novel_ratio_label": f"{n_novel} / {int(len(g))}",
                "adv_ratio_label": f"{int(adv_mask.sum())} / {int(len(g))}",
                "top_beneficial_aas": adv_preview,
                "cb_dist_A": float(best["cb_dist_A"]),
                "dist_site_b_A": float(best["dist_site_b_A"]),
                "n_true_rescues": int(g["exp_is_rescue"].sum()),
                "has_true_rescue": int(g["exp_is_rescue"].sum() > 0),
                "best_exp_y_ab": best_exp_y_ab,
            }
        )

    primary_sort = (
        ["best_pred_delta_epi", "best_pred_y_ab", "n_advantageous"]
        if rank_by == "pred_delta_epi"
        else ["best_pred_y_ab", "n_advantageous", "best_pred_delta_epi"]
    )
    out = pd.DataFrame(rows).sort_values(
        primary_sort,
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    out.insert(0, "site_rank", np.arange(1, len(out) + 1))
    return out


def summarize_first_shell_sites(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Summarize all unique 1st-shell residue positions and their deleterious mutations."""
    if df.empty:
        return []

    # Collect every residue annotated as 1st-shell in either slot (a or b)
    wt_by_pos: Dict[int, str] = {}
    for pos_col, wt_col, shell_col in [("pos_a", "wt_a", "shell_a"), ("pos_b", "wt_b", "shell_b")]:
        sub = df.loc[df[shell_col] == "1st", [pos_col, wt_col]].drop_duplicates()
        for p, w in zip(sub[pos_col].astype(int), sub[wt_col].astype(str)):
            wt_by_pos.setdefault(int(p), str(w))

    # Summarize deleterious 1st-shell mutations paired with 2nd-shell candidates
    del_sub = df[(df["shell_a"] == "1st") & (df["shell_b"] == "2nd") & (df["y_a"] < TAU_DEL)]
    muts_by_pos: Dict[int, List[Dict[str, Any]]] = {}
    for (pa, wa, ma), grp in del_sub.groupby(["pos_a", "wt_a", "mut_a"], sort=True):
        n_res = int(grp["is_rescue"].sum())
        muts_by_pos.setdefault(int(pa), []).append(
            {
                "mut": f"{wa}{int(pa)}{ma}",
                "y_a": round(float(grp["y_a"].mean()), 3),
                "n_2nd_rescues": n_res,
                "n_candidates": int(len(grp)),
            }
        )

    sites: List[Dict[str, Any]] = []
    for pos in sorted(wt_by_pos.keys()):
        wt = wt_by_pos[pos]
        del_list = sorted(
            muts_by_pos.get(pos, []),
            key=lambda m: (-int(m["n_2nd_rescues"]), float(m["y_a"]), str(m["mut"])),
        )
        total_rescues = sum(int(m["n_2nd_rescues"]) for m in del_list)
        n_rescued_muts = sum(1 for m in del_list if int(m["n_2nd_rescues"]) > 0)
        sites.append(
            {
                "pos_a": int(pos),
                "wt_a": wt,
                "site_label": f"{wt}{pos}",
                "n_deleterious": len(del_list),
                "n_rescued_muts": n_rescued_muts,
                "total_2nd_rescues": total_rescues,
                "best_query_label": del_list[0]["mut"] if del_list else None,
                "top_deleterious": del_list[:7],
            }
        )
    return sites


def _strip_pdb_for_viewer(raw_pdb_text: str, keep_chains: Tuple[str, ...]) -> str:
    """Drop crystallographic waters and metadata lines to minimize payload and parse time."""
    keep_set = set(keep_chains)
    out_lines: List[str] = []
    for line in raw_pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            resname = line[17:20].strip() if len(line) >= 20 else ""
            chain = line[21:22] if len(line) >= 22 else ""
            if resname in {"HOH", "WAT", "DOD"}:
                continue
            if keep_set and chain not in keep_set:
                continue
            out_lines.append(line)
        elif line.startswith(("HELIX ", "SHEET ", "TER", "END")):
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


@st.cache_data(max_entries=16, show_spinner=False)
def load_pdb_structure_cache(
    pdb_path_str: str,
    chain_id: str,
    partner_chain_id: Optional[str] = None,
    ligand_resn: Optional[str] = None,
) -> Dict[str, Any]:
    """Read and cache stripped PDB text, CB/CA coordinates, and optional ligand centroid."""
    pdb_path = Path(pdb_path_str)
    raw_text = pdb_path.read_text()
    keep_chains = (chain_id, partner_chain_id) if partner_chain_id else (chain_id,)
    stripped_text = _strip_pdb_for_viewer(raw_text, keep_chains)

    parser = PDBParser(QUIET=True)
    model = parser.get_structure(pdb_path.stem, str(pdb_path))[0]
    chain = model[chain_id]

    cb_ca_coords: Dict[int, List[float]] = {}
    for res in chain:
        hetflag, resseq, icode = res.id
        if hetflag != " " or str(icode).strip():
            continue
        atom = res["CB"] if (res.resname != "GLY" and "CB" in res) else res["CA"] if "CA" in res else None
        if atom is not None:
            xyz = atom.get_coord()
            cb_ca_coords[int(resseq)] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]

    ligand_centroid: Optional[List[float]] = None
    if ligand_resn:
        ligs = [r for r in chain if r.resname.strip() == ligand_resn]
        if ligs:
            coords = np.asarray(
                [a.get_coord() for a in ligs[0].get_atoms() if getattr(a, "element", "").strip().upper() != "H"],
                dtype=np.float64,
            )
            if len(coords) > 0:
                c = coords.mean(axis=0)
                ligand_centroid = [float(c[0]), float(c[1]), float(c[2])]

    return {
        "pdb_name": pdb_path.name,
        "pdb_text": stripped_text,
        "cb_ca_coords": cb_ca_coords,
        "ligand_centroid": ligand_centroid,
    }


def build_viewer_payload(
    *,
    dataset_key: str,
    top_df: pd.DataFrame,
    focused_idx: int,
    pos_a: int,
    wt_a: str,
    mut_a: str,
    meta: Dict[str, Any],
    pdb_path: Path,
    full_ranked_df: Optional[pd.DataFrame] = None,
    display_pos_b: Optional[Sequence[int]] = None,
    focused_pos_b_override: Optional[int] = None,
    compared_pos_b: Optional[Sequence[int]] = None,
    ligand_cfg: Optional[Dict[str, Any]] = None,
    compared_indices: Optional[Sequence[int]] = None,
    color_mode: str = "rank",
    substrate_class_by_pos: Optional[Dict[int, str]] = None,
    all_first_shell_dms: Optional[Sequence[int]] = None,
    all_second_shell_dms: Optional[Sequence[int]] = None,
    first_shell_site_summaries: Optional[Sequence[Dict[str, Any]]] = None,
    show_all_first_shell: bool = True,
    show_all_labels: bool = True,
    show_all_distances: bool = False,
    show_surface: bool = False,
    show_all_shells: bool = False,
    spin_enabled: bool = False,
    recenter_seq: int = 0,
    rank_by: str = "pred_y_ab",
    screen_mode: str = "dms",
) -> Dict[str, Any]:
    """Build JSON payload describing the 1st-shell site, all alterable 2nd-shell sites, and rich hover mutations."""
    protein = DATASET_TO_PROTEIN[dataset_key]
    sort_col = "pred_delta_epi" if rank_by == "pred_delta_epi" else "pred_y_ab"
    chain_id = str(meta["chain_id"])
    partner_chain_id = str(meta["partner_chain_id"]) if protein in {"gb1", "kras"} else None
    dms_to_pdb: Dict[int, int] = meta["dms_to_pdb_resnum"]

    lig_resn = (
        str(ligand_cfg["ligand_resn"])
        if ligand_cfg
        else ("PLP" if protein == "trpb" else ("GNP" if protein == "kras" else None))
    )
    pdb_cache = load_pdb_structure_cache(
        pdb_path_str=str(pdb_path),
        chain_id=chain_id,
        partner_chain_id=partner_chain_id,
        ligand_resn=lig_resn,
    )
    coords: Dict[int, List[float]] = pdb_cache["cb_ca_coords"]

    # Source dataframe for per-site advantageous mutation breakdown on hover
    source_df = full_ranked_df if (full_ranked_df is not None and not full_ranked_df.empty) else top_df
    clamped_idx = max(0, min(int(focused_idx), len(top_df) - 1))
    insp = top_df.iloc[clamped_idx]
    y_a_val = float(insp["y_a"])
    dist_site_a = float(insp["dist_site_a_A"]) if "dist_site_a_A" in insp else 0.0

    if focused_pos_b_override is not None:
        focused_pos_b = int(focused_pos_b_override)
        sub_focus = source_df[source_df["pos_b"] == focused_pos_b]
        if not sub_focus.empty:
            insp = sub_focus.sort_values(sort_col, ascending=False, kind="mergesort").iloc[0]
    else:
        focused_pos_b = int(insp["pos_b"])

    pdb_res_a = int(dms_to_pdb[pos_a])
    pdb_res_focused = int(dms_to_pdb[focused_pos_b])

    # Determine which unique 2nd-shell positions to highlight simultaneously
    if display_pos_b is not None:
        ordered_positions = [int(p) for p in dict.fromkeys(display_pos_b)]
    else:
        ordered_positions = [int(p) for p in dict.fromkeys(top_df["pos_b"].astype(int).tolist())]
    if focused_pos_b not in ordered_positions:
        ordered_positions.insert(0, focused_pos_b)

    # Multi-selected comparison candidates (distinct positions from focused)
    compared_candidates: List[Dict[str, Any]] = []
    compared_pos_set = set()
    if compared_pos_b:
        for cpb_raw in compared_pos_b:
            cpb = int(cpb_raw)
            if cpb == focused_pos_b or cpb in compared_pos_set:
                continue
            sub_c = source_df[source_df["pos_b"] == cpb]
            if sub_c.empty:
                continue
            crow = sub_c.sort_values(sort_col, ascending=False, kind="mergesort").iloc[0]
            pdb_cpb = int(dms_to_pdb[cpb])
            if pdb_cpb not in coords:
                continue
            compared_pos_set.add(cpb)
            if cpb not in ordered_positions:
                ordered_positions.append(cpb)
            compared_candidates.append(
                {
                    "rank": int(crow["rank"]),
                    "pos_b": cpb,
                    "pdb_res": pdb_cpb,
                    "label": str(crow["rescue_mut"]),
                    "cb_dist": float(crow["cb_dist_A"]),
                    "pred_delta_epi": float(crow["pred_delta_epi"]),
                    "exp_is_rescue": int(crow["exp_is_rescue"]) == 1,
                    "xyz": coords[pdb_cpb],
                }
            )
    elif compared_indices:
        for raw_idx in compared_indices:
            ci = int(raw_idx)
            if ci < 0 or ci >= len(top_df) or ci == clamped_idx:
                continue
            crow = top_df.iloc[ci]
            cpb = int(crow["pos_b"])
            if cpb == focused_pos_b or cpb in compared_pos_set:
                continue
            pdb_cpb = int(dms_to_pdb[cpb])
            if pdb_cpb not in coords:
                continue
            compared_pos_set.add(cpb)
            compared_candidates.append(
                {
                    "rank": int(crow["rank"]),
                    "pos_b": cpb,
                    "pdb_res": pdb_cpb,
                    "label": str(crow["rescue_mut"]),
                    "cb_dist": float(crow["cb_dist_A"]),
                    "pred_delta_epi": float(crow["pred_delta_epi"]),
                    "exp_is_rescue": int(crow["exp_is_rescue"]) == 1,
                    "xyz": coords[pdb_cpb],
                }
            )

    # Build rich per-site payloads including advantageous mutation lists for 3D hover tooltips
    has_status_col = "pair_status" in source_df.columns
    second_shell_sites: List[Dict[str, Any]] = []
    for site_idx, pb in enumerate(ordered_positions, start=1):
        pdb_pb = int(dms_to_pdb[pb])
        if pdb_pb not in coords:
            continue
        grp = source_df[source_df["pos_b"] == pb].sort_values(
            sort_col, ascending=False, kind="mergesort"
        ).reset_index(drop=True)
        if grp.empty:
            continue

        best_row = grp.iloc[0]
        gains = grp["pred_y_ab"] - float(best_row["y_a"])
        adv_mask = (grp["pred_delta_epi"] > ADVANTAGE_EPI_THRESHOLD) | (gains > ADVANTAGE_GAIN_THRESHOLD)
        n_adv = int(adv_mask.sum())
        n_tested = int(len(grp))
        n_res = int(grp["exp_is_rescue"].sum())

        if has_status_col:
            site_status = str(best_row["pair_status"])
            n_novel = int((grp["pair_status"].astype(str) != "Measured").sum())
        else:
            site_status = "Measured"
            n_novel = 0

        # Prioritize advantageous mutations in hover table; fall back to top 4 overall if none pass threshold
        hover_src = grp[adv_mask] if n_adv > 0 else grp.head(4)
        hover_muts: List[Dict[str, Any]] = []
        for _, mrow in hover_src.head(7).iterrows():
            m_gain = float(mrow["pred_y_ab"]) - float(mrow["y_a"])
            m_epi = float(mrow["pred_delta_epi"])
            m_status = str(mrow["pair_status"]) if has_status_col else "Measured"
            hover_muts.append(
                {
                    "mut": str(mrow["rescue_mut"]),
                    "mut_aa": str(mrow["mut_b"]),
                    "rank": int(mrow["rank"]),
                    "pred_delta_epi": round(m_epi, 3),
                    "pred_y_ab": round(float(mrow["pred_y_ab"]), 3),
                    "fitness_gain": round(m_gain, 3),
                    "exp_is_rescue": int(mrow["exp_is_rescue"]) == 1,
                    "pair_status": m_status,
                    "is_advantageous": bool(
                        m_epi > ADVANTAGE_EPI_THRESHOLD or m_gain > ADVANTAGE_GAIN_THRESHOLD
                    ),
                }
            )

        sub_cls = substrate_class_by_pos.get(pb, "Non-rescue") if substrate_class_by_pos else None
        top_muts = [str(m) for m in grp["rescue_mut"].tolist()[:6]]
        star = " ★" if n_res > 0 else (" ◇" if (screen_mode == "virtual" and site_status != "Measured") else "")
        if n_adv > 0:
            short_label = f"{best_row['wt_b']}{pb} (+{n_adv} adv){star}"
        else:
            short_label = f"{best_row['wt_b']}{pb} ({best_row['rescue_mut']}){star}"

        second_shell_sites.append(
            {
                "site_rank": site_idx,
                "pos_b": pb,
                "pdb_res": pdb_pb,
                "wt_b": str(best_row["wt_b"]),
                "site_status": site_status,
                "best_rank": int(best_row["rank"]),
                "best_mut": str(best_row["rescue_mut"]),
                "top_muts": top_muts,
                "hover_muts": hover_muts,
                "n_advantageous": n_adv,
                "n_tested": n_tested,
                "n_novel": n_novel,
                "n_true_rescues": n_res,
                "best_pred_delta_epi": float(grp["pred_delta_epi"].max()),
                "best_pred_y_ab": float(best_row["pred_y_ab"]),
                "cb_dist": float(best_row["cb_dist_A"]),
                "dist_site_b": float(best_row["dist_site_b_A"]),
                "has_true_rescue": n_res > 0,
                "substrate_class": sub_cls,
                "xyz": coords[pdb_pb],
                "is_focused": pb == focused_pos_b,
                "is_compared": pb in compared_pos_set,
                "short_label": short_label,
            }
        )

    epi_vals = [float(s["best_pred_delta_epi"]) for s in second_shell_sites]
    epi_min = min(epi_vals) if epi_vals else 0.0
    epi_max = max(epi_vals) if epi_vals else 1.0

    effective_color_mode = color_mode if (color_mode != "substrate" or protein == "ctxm14") else "rank"
    for site in second_shell_sites:
        site["epi_color"] = _interp_epi_hex(float(site["best_pred_delta_epi"]), epi_min, epi_max)
        sub_cls = site.get("substrate_class") or "Non-rescue"
        site["substrate_color"] = _SUBSTRATE_CLASS_COLORS.get(sub_cls, "#90A4AE")
        src_cls = str(site.get("site_status") or "Measured")
        site["source_color"] = _SOURCE_CLASS_COLORS.get(src_cls, "#90A4AE")
        if effective_color_mode == "epistasis":
            site["display_color"] = site["epi_color"]
        elif effective_color_mode == "substrate":
            site["display_color"] = site["substrate_color"]
        elif effective_color_mode == "source":
            site["display_color"] = site["source_color"]
        else:
            if screen_mode == "virtual":
                if site["n_advantageous"] > 0 or site["has_true_rescue"]:
                    site["display_color"] = site["source_color"]
                else:
                    site["display_color"] = "#78909C"
            elif site["has_true_rescue"]:
                site["display_color"] = "#81C784"
            elif site["n_advantageous"] > 0:
                site["display_color"] = "#4DB6AC"
            else:
                site["display_color"] = "#78909C"

    ligand_payload: Optional[Dict[str, Any]] = None
    if protein == "ctxm14" and ligand_cfg is not None:
        ligand_payload = {
            "resn": str(ligand_cfg["ligand_resn"]),
            "label": str(ligand_cfg["ligand_label"]),
            "color": str(ligand_cfg["ligand_color"]),
            "label_fg": str(ligand_cfg["label_fg"]),
            "centroid": pdb_cache["ligand_centroid"],
        }
    elif protein == "trpb":
        ligand_payload = {
            "resn": "PLP",
            "label": "PLP Cofactor",
            "color": "#FFB300",
            "label_fg": "#0e1117",
            "centroid": pdb_cache["ligand_centroid"],
        }
    elif protein == "kras":
        ligand_payload = {
            "resn": "GNP",
            "label": "GTP analog (GNP)",
            "color": "#FFB300",
            "label_fg": "#0e1117",
            "centroid": pdb_cache["ligand_centroid"],
        }

    catalytic_pdb_resi = (
        [int(dms_to_pdb[p]) for p in CTXM14_CATALYTIC_POSITIONS] if protein == "ctxm14" else []
    )
    all_first_pdb = (
        sorted({int(dms_to_pdb[int(p)]) for p in all_first_shell_dms if int(p) in dms_to_pdb})
        if all_first_shell_dms
        else []
    )
    all_second_pdb = (
        sorted({int(dms_to_pdb[int(p)]) for p in all_second_shell_dms if int(p) in dms_to_pdb})
        if all_second_shell_dms
        else []
    )

    first_shell_sites_payload: List[Dict[str, Any]] = []
    if first_shell_site_summaries:
        for s in first_shell_site_summaries:
            pa = int(s["pos_a"])
            pdb_pa = dms_to_pdb.get(pa)
            if pdb_pa is None or int(pdb_pa) not in coords:
                continue
            first_shell_sites_payload.append(
                {
                    **s,
                    "pdb_res": int(pdb_pa),
                    "xyz": coords[int(pdb_pa)],
                    "is_active": pa == int(pos_a),
                }
            )
    elif all_first_shell_dms:
        for pa in sorted({int(p) for p in all_first_shell_dms}):
            pdb_pa = dms_to_pdb.get(pa)
            if pdb_pa is None or int(pdb_pa) not in coords:
                continue
            first_shell_sites_payload.append(
                {
                    "pos_a": pa,
                    "wt_a": wt_a if pa == int(pos_a) else "",
                    "site_label": f"{wt_a}{pa}" if pa == int(pos_a) else str(pa),
                    "n_deleterious": 0,
                    "n_rescued_muts": 0,
                    "total_2nd_rescues": 0,
                    "best_query_label": None,
                    "top_deleterious": [],
                    "pdb_res": int(pdb_pa),
                    "xyz": coords[int(pdb_pa)],
                    "is_active": pa == int(pos_a),
                }
            )

    focused_site_info = next((s for s in second_shell_sites if s["pos_b"] == focused_pos_b), None)
    return {
        "pdb_key": f"{dataset_key}::{pdb_cache['pdb_name']}",
        "pdb_name": pdb_cache["pdb_name"],
        "pdb_text": pdb_cache["pdb_text"],
        "protein": protein,
        "chain_id": chain_id,
        "partner_chain_id": partner_chain_id,
        "catalytic_pdb_resi": catalytic_pdb_resi,
        "all_first_shell_pdb": all_first_pdb,
        "all_second_shell_pdb": all_second_pdb,
        "first_shell_sites": first_shell_sites_payload,
        "ligand": ligand_payload,
        "first_shell": {
            "pos_a": int(pos_a),
            "pdb_res": pdb_res_a,
            "label": f"{wt_a}{pos_a}{mut_a}",
            "y_a": round(y_a_val, 3),
            "dist_site_a": round(dist_site_a, 2),
            "xyz": coords[pdb_res_a],
        },
        "focused": {
            "rank": int(insp["rank"]),
            "pos_b": focused_pos_b,
            "pdb_res": pdb_res_focused,
            "label": str(insp["rescue_mut"]),
            "site_label": f"{insp['wt_b']}{focused_pos_b}",
            "n_advantageous": int(focused_site_info["n_advantageous"]) if focused_site_info else 0,
            "cb_dist": float(insp["cb_dist_A"]),
            "pred_delta_epi": float(insp["pred_delta_epi"]),
            "exp_is_rescue": int(insp["exp_is_rescue"]) == 1,
            "xyz": coords[pdb_res_focused],
        },
        "compared": compared_candidates,
        "second_shell_sites": second_shell_sites,
        "color_mode": effective_color_mode,
        "epi_range": [float(epi_min), float(epi_max)],
        "show_all_first_shell": bool(show_all_first_shell),
        "show_all_labels": bool(show_all_labels),
        "show_all_distances": bool(show_all_distances),
        "show_surface": bool(show_surface),
        "show_all_shells": bool(show_all_shells),
        "spin_enabled": bool(spin_enabled),
        "recenter_seq": int(recenter_seq),
    }


_VIEWER_HTML = """
<div class="fp-mol-viewer-shell">
  <div class="fp-mol-stage">
    <div class="fp-mol-canvas" role="img" aria-label="Interactive 3D wild-type protein structure viewer"></div>
    <div class="fp-mol-status" aria-live="polite">Loading 3D structure...</div>
    <div class="fp-mol-zoom-controls">
      <button type="button" class="fp-mol-zbtn fp-zoom-in" title="Zoom in" aria-label="Zoom in">+</button>
      <button type="button" class="fp-mol-zbtn fp-zoom-out" title="Zoom out" aria-label="Zoom out">−</button>
    </div>
  </div>
  <div class="fp-mol-inspector" aria-live="polite"></div>
</div>
"""

_VIEWER_CSS = """
.fp-mol-viewer-shell {
  display: flex;
  flex-direction: row;
  align-items: stretch;
  width: 100%;
  height: 455px;
  background: #0e1117;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  overflow: hidden;
  box-sizing: border-box;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
}
.fp-mol-viewer-shell .fp-mol-stage {
  position: relative;
  flex: 1 1 auto;
  min-width: 0;
  height: 100%;
}
.fp-mol-viewer-shell .fp-mol-canvas {
  position: relative;
  width: 100%;
  height: 100%;
}
.fp-mol-viewer-shell .fp-mol-status {
  position: absolute;
  left: 10px;
  bottom: 8px;
  z-index: 20;
  padding: 3px 8px;
  border-radius: 4px;
  font-size: 11px;
  line-height: 1.3;
  color: #cfd8dc;
  background: rgba(14, 17, 23, 0.80);
  border: 1px solid rgba(255, 255, 255, 0.12);
  pointer-events: none;
}
.fp-mol-viewer-shell .fp-mol-status.fp-error {
  color: #ffcdd2;
  background: rgba(183, 28, 28, 0.88);
  border-color: rgba(255, 138, 128, 0.5);
}
.fp-mol-viewer-shell .fp-mol-zoom-controls {
  position: absolute;
  right: 10px;
  bottom: 8px;
  z-index: 22;
  display: flex;
  align-items: center;
  gap: 4px;
}
.fp-mol-viewer-shell .fp-mol-zbtn {
  appearance: none;
  border: 1px solid rgba(255, 255, 255, 0.18);
  background: rgba(15, 23, 42, 0.84);
  color: #e2e8f0;
  border-radius: 4px;
  padding: 3px 7px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  font-size: 11px;
  font-weight: 600;
  line-height: 1.25;
  cursor: pointer;
}
.fp-mol-viewer-shell .fp-mol-zbtn:hover {
  background: rgba(30, 41, 59, 0.95);
  border-color: rgba(148, 163, 184, 0.45);
}
.fp-mol-viewer-shell .fp-mol-zbtn.fp-active {
  background: rgba(37, 99, 235, 0.85);
  border-color: rgba(96, 165, 250, 0.7);
  color: #ffffff;
}
.fp-mol-viewer-shell .fp-mol-inspector {
  flex: 0 0 295px;
  width: 295px;
  height: 100%;
  overflow-y: auto;
  border-left: 2px solid rgba(148, 163, 184, 0.24);
  background: #111827;
  color: #f1f5f9;
  padding: 10px 11px;
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  gap: 6px;
  transition: border-color 120ms ease, background-color 120ms ease;
}
.fp-mol-viewer-shell .fp-mol-inspector.fp-hover-active {
  border-left-color: #69f0ae;
  background: #0f1c2e;
}
.fp-mol-viewer-shell .fp-mol-inspector.fp-hover-first {
  border-left-color: #ff6b6b;
  background: #23141a;
}
.fp-mol-viewer-shell .fp-mol-hover-header {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 3px;
}
.fp-mol-viewer-shell .fp-mol-hover-title-wrap {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.fp-mol-viewer-shell .fp-mol-mode-pill {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 2px 6px;
  border-radius: 999px;
  background: rgba(105, 240, 174, 0.16);
  color: #69f0ae;
  border: 1px solid rgba(105, 240, 174, 0.35);
}
.fp-mol-viewer-shell .fp-mol-mode-pill.fp-pill-focused {
  background: rgba(96, 165, 250, 0.16);
  color: #93c5fd;
  border-color: rgba(96, 165, 250, 0.35);
}
.fp-mol-viewer-shell .fp-mol-mode-pill.fp-pill-first {
  background: rgba(255, 107, 107, 0.18);
  color: #ff8a80;
  border-color: rgba(255, 107, 107, 0.4);
}
.fp-mol-viewer-shell .fp-mol-hover-title {
  font-weight: 700;
  font-size: 13px;
  color: #f8fafc;
}
.fp-mol-viewer-shell .fp-mol-hover-dist {
  font-size: 11px;
  color: #94a3b8;
}
.fp-mol-viewer-shell .fp-mol-hover-sub {
  font-size: 11px;
  color: #cbd5e1;
  line-height: 1.35;
}
.fp-mol-viewer-shell .fp-mol-mut-grid {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.fp-mol-viewer-shell .fp-mol-mut-chip {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  padding: 5px 7px;
  border-radius: 5px;
  background: rgba(30, 41, 59, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.2);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.fp-mol-viewer-shell .fp-mol-mut-chip.fp-chip-rescue {
  border-color: rgba(251, 191, 36, 0.45);
  background: rgba(66, 32, 6, 0.32);
}
.fp-mol-viewer-shell .fp-mol-mut-chip.fp-chip-novel-pair {
  border-color: rgba(56, 189, 248, 0.45);
  background: rgba(12, 74, 110, 0.30);
}
.fp-mol-viewer-shell .fp-mol-mut-chip.fp-chip-novel-site {
  border-color: rgba(192, 132, 252, 0.45);
  background: rgba(88, 28, 135, 0.30);
}
.fp-mol-viewer-shell .fp-src-pill {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 9.5px;
  font-weight: 700;
  letter-spacing: 0.02em;
  margin-left: 5px;
  vertical-align: middle;
}
.fp-mol-viewer-shell .fp-src-measured {
  background: rgba(34, 197, 94, 0.22);
  color: #86efac;
  border: 1px solid rgba(34, 197, 94, 0.45);
}
.fp-mol-viewer-shell .fp-src-novel-pair {
  background: rgba(56, 189, 248, 0.20);
  color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.45);
}
.fp-mol-viewer-shell .fp-src-novel-site {
  background: rgba(192, 132, 252, 0.22);
  color: #d8b4fe;
  border: 1px solid rgba(192, 132, 252, 0.45);
}
.fp-mol-viewer-shell .fp-mol-mut-name {
  font-weight: 700;
  color: #f8fafc;
}
.fp-mol-viewer-shell .fp-mol-mut-stats {
  color: #cbd5e1;
  white-space: nowrap;
}
.fp-mol-viewer-shell .fp-pos-val {
  color: #69f0ae;
  font-weight: 600;
}
.fp-mol-viewer-shell .fp-neg-val {
  color: #94a3b8;
}
.fp-mol-viewer-shell .fp-star-badge {
  color: #fbbf24;
  font-weight: 700;
  margin-left: 3px;
}
.fp-mol-viewer-shell .fp-mol-hover-foot {
  margin-top: auto;
  padding-top: 4px;
  font-size: 10.5px;
  line-height: 1.35;
  color: #94a3b8;
}
@media (max-width: 560px) {
  .fp-mol-viewer-shell {
    flex-direction: column;
    height: auto;
  }
  .fp-mol-viewer-shell .fp-mol-stage {
    height: 360px;
  }
  .fp-mol-viewer-shell .fp-mol-inspector {
    flex: none;
    width: 100%;
    height: auto;
    border-left: none;
    border-top: 2px solid rgba(148, 163, 184, 0.24);
  }
}
"""

_VIEWER_JS = """
const CDN_URLS = [
  "https://cdn.jsdelivr.net/npm/3dmol@3.0.0/build/3Dmol-min.js",
  "https://3dmol.org/build/3Dmol-min.js",
];

function loadScriptOnce(url) {
  return new Promise((resolve, reject) => {
    let savedExports, savedModule;
    const hadExports = typeof window.exports !== "undefined";
    const hadModule = typeof window.module !== "undefined";
    if (hadExports) savedExports = window.exports;
    if (hadModule) savedModule = window.module;

    const tag = document.createElement("script");
    tag.src = url;
    tag.async = true;
    tag.onload = () => {
      if (hadExports) window.exports = savedExports;
      if (hadModule) window.module = savedModule;
      if (typeof window.$3Dmol !== "undefined") {
        resolve(window.$3Dmol);
      } else {
        reject(new Error("3Dmol loaded without exposing $3Dmol"));
      }
    };
    tag.onerror = () => {
      if (hadExports) window.exports = savedExports;
      if (hadModule) window.module = savedModule;
      reject(new Error("Unable to load " + url));
    };
    document.head.appendChild(tag);
  });
}

function ensure3Dmol() {
  if (typeof window.$3Dmol !== "undefined") {
    return Promise.resolve(window.$3Dmol);
  }
  if (!window.__fpMutPred3DmolPromise) {
    window.__fpMutPred3DmolPromise = loadScriptOnce(CDN_URLS[0]).catch(() =>
      loadScriptOnce(CDN_URLS[1])
    );
  }
  return window.__fpMutPred3DmolPromise;
}

const INSTANCES = new WeakMap();

function buildFocusSelection(data, includeAllSecondShell) {
  const resi = [data.first_shell.pdb_res];
  if (includeAllSecondShell) {
    for (const s of data.second_shell_sites) {
      if (!resi.includes(s.pdb_res)) resi.push(s.pdb_res);
    }
  } else {
    if (data.focused && !resi.includes(data.focused.pdb_res)) {
      resi.push(data.focused.pdb_res);
    }
    if (data.compared) {
      for (const c of data.compared) {
        if (!resi.includes(c.pdb_res)) resi.push(c.pdb_res);
      }
    }
  }
  if (data.protein === "ctxm14" && data.ligand) {
    return {
      or: [
        { chain: data.chain_id, resi },
        { chain: data.chain_id, resn: data.ligand.resn },
      ],
    };
  }
  return { chain: data.chain_id, resi };
}

function fmtSigned(v, digits = 2) {
  const n = Number(v);
  return (n >= 0 ? "+" : "") + n.toFixed(digits);
}

function showFirstShellInspector(inspectorEl, fsSite, activeQuery) {
  if (!inspectorEl || !fsSite) return;
  inspectorEl.classList.remove("fp-hover-active");
  inspectorEl.classList.add("fp-hover-first");
  inspectorEl.textContent = "";

  const hdr = document.createElement("div");
  hdr.className = "fp-mol-hover-header";

  const titleWrap = document.createElement("div");
  titleWrap.className = "fp-mol-hover-title-wrap";
  const pill = document.createElement("span");
  pill.className = "fp-mol-mode-pill fp-pill-first";
  pill.textContent = fsSite.is_active ? "Active 1st-shell" : "1st-shell site";
  const title = document.createElement("div");
  title.className = "fp-mol-hover-title";
  title.textContent = fsSite.is_active && activeQuery ? activeQuery.label : fsSite.site_label;
  titleWrap.appendChild(pill);
  titleWrap.appendChild(title);

  const dist = document.createElement("div");
  dist.className = "fp-mol-hover-dist";
  const rescuedTxt =
    fsSite.total_2nd_rescues > 0 ? ` • ${fsSite.total_2nd_rescues} ★ rescues` : "";
  dist.textContent = `${fsSite.n_deleterious} deleterious mut${fsSite.n_deleterious === 1 ? "" : "s"}${rescuedTxt}`;
  hdr.appendChild(titleWrap);
  hdr.appendChild(dist);
  inspectorEl.appendChild(hdr);

  if (fsSite.is_active && activeQuery) {
    const sub = document.createElement("div");
    sub.className = "fp-mol-hover-sub";
    sub.textContent = `Current query: y_A = ${fmtSigned(activeQuery.y_a, 2)} • ${activeQuery.dist_site_a.toFixed(2)} Å to active site / interface`;
    inspectorEl.appendChild(sub);
  }

  const muts = fsSite.top_deleterious || [];
  if (muts.length > 0) {
    const grid = document.createElement("div");
    grid.className = "fp-mol-mut-grid";
    for (const m of muts.slice(0, 7)) {
      const chip = document.createElement("div");
      chip.className = "fp-mol-mut-chip" + (m.n_2nd_rescues > 0 ? " fp-chip-rescue" : "");

      const name = document.createElement("span");
      name.className = "fp-mol-mut-name";
      name.textContent = m.mut;
      if (m.n_2nd_rescues > 0) {
        const star = document.createElement("span");
        star.className = "fp-star-badge";
        star.textContent = `★${m.n_2nd_rescues}`;
        name.appendChild(star);
      }

      const stats = document.createElement("span");
      stats.className = "fp-mol-mut-stats";
      stats.textContent = `y_A ${fmtSigned(m.y_a, 2)}`;

      chip.appendChild(name);
      chip.appendChild(stats);
      grid.appendChild(chip);
    }
    inspectorEl.appendChild(grid);
  } else {
    const empty = document.createElement("div");
    empty.className = "fp-mol-hover-sub";
    empty.textContent = "1st-shell active-site / interface residue (no deleterious 1st–2nd pairs in dataset).";
    inspectorEl.appendChild(empty);
  }

  const foot = document.createElement("div");
  foot.className = "fp-mol-hover-foot";
  if (!fsSite.is_active && fsSite.best_query_label) {
    foot.textContent = `Click residue to switch query to ${fsSite.best_query_label} (zero model reload)`;
  } else {
    foot.textContent = "Hover any green/teal 2nd-shell residue to inspect its advantageous mutations";
  }
  inspectorEl.appendChild(foot);
}

function showSiteInspector(inspectorEl, site, isHovering) {
  if (!inspectorEl || !site) return;
  inspectorEl.classList.remove("fp-hover-first");
  inspectorEl.classList.toggle("fp-hover-active", Boolean(isHovering));
  inspectorEl.textContent = "";

  const hdr = document.createElement("div");
  hdr.className = "fp-mol-hover-header";

  const titleWrap = document.createElement("div");
  titleWrap.className = "fp-mol-hover-title-wrap";
  const pill = document.createElement("span");
  pill.className = "fp-mol-mode-pill" + (isHovering ? "" : " fp-pill-focused");
  pill.textContent = isHovering ? "Hovering" : "Focused";
  const title = document.createElement("div");
  title.className = "fp-mol-hover-title";
  title.textContent = `${site.wt_b}${site.pos_b} (Site #${site.site_rank})`;
  if (site.site_status) {
    const srcPill = document.createElement("span");
    const srcCls =
      site.site_status === "Novel site"
        ? "fp-src-novel-site"
        : site.site_status === "Novel pair"
          ? "fp-src-novel-pair"
          : "fp-src-measured";
    srcPill.className = `fp-src-pill ${srcCls}`;
    srcPill.textContent = site.site_status === "Measured" ? "Real DMS" : site.site_status;
    title.appendChild(srcPill);
  }
  titleWrap.appendChild(pill);
  titleWrap.appendChild(title);

  const dist = document.createElement("div");
  dist.className = "fp-mol-hover-dist";
  const virtTxt = site.n_novel > 0 ? ` • ${site.n_novel}/${site.n_tested} virtual` : "";
  dist.textContent = `Cβ–Cβ ${site.cb_dist.toFixed(2)} Å • ${site.n_advantageous}/${site.n_tested} advantageous${virtTxt}${site.n_true_rescues > 0 ? ` • ${site.n_true_rescues} ★` : ""}`;
  hdr.appendChild(titleWrap);
  hdr.appendChild(dist);

  inspectorEl.appendChild(hdr);

  if (site.substrate_class) {
    const sub = document.createElement("div");
    sub.className = "fp-mol-hover-sub";
    sub.textContent = `CTX-M-14 substrate class: ${site.substrate_class}`;
    inspectorEl.appendChild(sub);
  }

  const muts = site.hover_muts || [];
  if (muts.length > 0) {
    const grid = document.createElement("div");
    grid.className = "fp-mol-mut-grid";
    for (const m of muts.slice(0, 7)) {
      const chip = document.createElement("div");
      const statusChipCls =
        m.pair_status === "Novel site"
          ? " fp-chip-novel-site"
          : m.pair_status === "Novel pair"
            ? " fp-chip-novel-pair"
            : "";
      chip.className = "fp-mol-mut-chip" + (m.exp_is_rescue ? " fp-chip-rescue" : statusChipCls);

      const name = document.createElement("span");
      name.className = "fp-mol-mut-name";
      name.textContent = m.mut;
      if (m.exp_is_rescue) {
        const star = document.createElement("span");
        star.className = "fp-star-badge";
        star.textContent = "★";
        name.appendChild(star);
      } else if (m.pair_status && m.pair_status !== "Measured") {
        const vtag = document.createElement("span");
        vtag.className =
          "fp-src-pill " +
          (m.pair_status === "Novel site" ? "fp-src-novel-site" : "fp-src-novel-pair");
        vtag.textContent = m.pair_status === "Novel site" ? "Virt" : "Nov";
        name.appendChild(vtag);
      }

      const stats = document.createElement("span");
      stats.className = "fp-mol-mut-stats";
      const epiSpan = document.createElement("span");
      epiSpan.className = m.pred_delta_epi > 0.05 ? "fp-pos-val" : "fp-neg-val";
      epiSpan.textContent = `Δ ${fmtSigned(m.pred_delta_epi, 2)}`;
      const sep = document.createTextNode(" | ");
      const gainSpan = document.createElement("span");
      gainSpan.className = m.fitness_gain > 0.05 ? "fp-pos-val" : "fp-neg-val";
      gainSpan.textContent = `↑ ${fmtSigned(m.fitness_gain, 2)}`;
      stats.appendChild(epiSpan);
      stats.appendChild(sep);
      stats.appendChild(gainSpan);

      chip.appendChild(name);
      chip.appendChild(stats);
      grid.appendChild(chip);
    }
    inspectorEl.appendChild(grid);
  }

  const foot = document.createElement("div");
  foot.className = "fp-mol-hover-foot";
  const shown = Math.min(7, muts.length);
  const extra = Math.max(0, (site.n_advantageous || 0) - shown);
  const extraTxt = extra > 0 ? `+${extra} more advantageous • ` : "";
  foot.textContent = isHovering
    ? `${extraTxt}Δ = Pred Δ_epi, ↑ = Gain vs y_A • Click residue to lock focus`
    : `${extraTxt}Δ = Pred Δ_epi, ↑ = Gain vs y_A • Hover any highlighted residue on the left`;
  inspectorEl.appendChild(foot);
}

function showDefaultFocusedInspector(state, data) {
  if (!state.inspectorEl || !data) return;
  const focusedSite =
    (data.second_shell_sites || []).find((s) => s.is_focused) ||
    (data.second_shell_sites || [])[0];
  if (focusedSite) {
    showSiteInspector(state.inspectorEl, focusedSite, false);
  }
}

function applyScene(state, data) {
  const viewer = state.viewer;
  if (!viewer || !data) return;

  const pdbChanged = state.loadedPdbKey !== data.pdb_key;
  if (pdbChanged) {
    viewer.clear();
    viewer.setBackgroundColor("0x0e1117");
    viewer.addModel(data.pdb_text, "pdb");
    if (typeof viewer.setHoverDuration === "function") {
      viewer.setHoverDuration(120);
    }
    state.loadedPdbKey = data.pdb_key;
    state.surfaceActive = false;
  } else {
    viewer.removeAllLabels();
    viewer.removeAllShapes();
    viewer.setClickable({}, false);
    viewer.setHoverable({}, false);
  }
  showDefaultFocusedInspector(state, data);

  // Base ribbon style
  viewer.setStyle({}, {});
  viewer.setStyle(
    { chain: data.chain_id, hetflag: false },
    { cartoon: { color: "#90A4AE", opacity: 0.85 } }
  );

  // Optional full 1st/2nd shell architecture overlay
  if (data.show_all_shells) {
    if (data.all_first_shell_pdb && data.all_first_shell_pdb.length > 0) {
      viewer.addStyle(
        { chain: data.chain_id, resi: data.all_first_shell_pdb },
        { line: { color: "#EF9A9A", linewidth: 1.8 } }
      );
    }
    if (data.all_second_shell_pdb && data.all_second_shell_pdb.length > 0) {
      viewer.addStyle(
        { chain: data.chain_id, resi: data.all_second_shell_pdb },
        { line: { color: "#80CBC4", linewidth: 1.8 } }
      );
    }
  }

  // Structural & bound-ligand context
  if (data.protein === "ctxm14") {
    if (data.catalytic_pdb_resi && data.catalytic_pdb_resi.length > 0) {
      viewer.addStyle(
        { chain: data.chain_id, resi: data.catalytic_pdb_resi },
        { stick: { color: "#FFB74D", radius: 0.14 } }
      );
    }
    if (data.ligand) {
      viewer.setStyle(
        { chain: data.chain_id, resn: data.ligand.resn },
        {
          stick: { color: data.ligand.color, radius: 0.26 },
          sphere: { color: data.ligand.color, scale: 0.34 },
        }
      );
      if (data.ligand.centroid) {
        const [lx, ly, lz] = data.ligand.centroid;
        viewer.addLabel(data.ligand.label, {
          position: { x: lx, y: ly, z: lz },
          backgroundColor: data.ligand.color,
          fontColor: data.ligand.label_fg,
          fontSize: 12,
          backgroundOpacity: 0.92,
        });
      }
    }
  } else if (data.protein === "trpb" && data.ligand) {
    viewer.setStyle(
      { chain: data.chain_id, resn: data.ligand.resn },
      {
        stick: { color: data.ligand.color, radius: 0.24 },
        sphere: { color: data.ligand.color, scale: 0.30 },
      }
    );
    if (data.ligand.centroid) {
      const [lx, ly, lz] = data.ligand.centroid;
      viewer.addLabel(data.ligand.label, {
        position: { x: lx, y: ly, z: lz },
        backgroundColor: data.ligand.color,
        fontColor: data.ligand.label_fg,
        fontSize: 11,
        backgroundOpacity: 0.9,
      });
    }
  } else if (data.protein === "gb1" && data.partner_chain_id) {
    viewer.setStyle(
      { chain: data.partner_chain_id, hetflag: false },
      { cartoon: { color: "#64B5F6", opacity: 0.55 } }
    );
  } else if (data.protein === "kras") {
    if (data.partner_chain_id) {
      viewer.setStyle(
        { chain: data.partner_chain_id, hetflag: false },
        { cartoon: { color: "#64B5F6", opacity: 0.55 } }
      );
    }
    if (data.ligand) {
      viewer.setStyle(
        { chain: data.chain_id, resn: data.ligand.resn },
        {
          stick: { color: data.ligand.color, radius: 0.22 },
          sphere: { color: data.ligand.color, scale: 0.28 },
        }
      );
      if (data.ligand.centroid) {
        const [lx, ly, lz] = data.ligand.centroid;
        viewer.addLabel(data.ligand.label, {
          position: { x: lx, y: ly, z: lz },
          backgroundColor: data.ligand.color,
          fontColor: data.ligand.label_fg,
          fontSize: 11,
          backgroundOpacity: 0.88,
        });
      }
    }
  }

  const [ax, ay, az] = data.first_shell.xyz;

  // Render all alterable 2nd-shell positions simultaneously
  for (const site of data.second_shell_sites) {
    if (!site.is_focused && !site.is_compared) {
      const siteColor = site.display_color || "#4DB6AC";
      const hasAdv = (site.n_advantageous || 0) > 0;
      viewer.addStyle(
        { chain: data.chain_id, resi: site.pdb_res },
        {
          stick: { color: siteColor, radius: hasAdv ? 0.22 : 0.16 },
          sphere: { color: siteColor, scale: hasAdv ? 0.26 : 0.20 },
        }
      );
      if (data.show_all_distances && site.xyz) {
        viewer.addCylinder({
          start: { x: ax, y: ay, z: az },
          end: { x: site.xyz[0], y: site.xyz[1], z: site.xyz[2] },
          radius: 0.045,
          dashed: true,
          color: "#78909C",
        });
      }
      if (data.show_all_labels && site.xyz) {
        viewer.addLabel(site.short_label, {
          position: { x: site.xyz[0], y: site.xyz[1], z: site.xyz[2] },
          backgroundColor: "#1F2A33",
          fontColor: "#E0F2F1",
          fontSize: 10.5,
          backgroundOpacity: 0.86,
        });
      }
    }

    // Fast click + rich hover breakdown on every highlighted 2nd-shell residue
    viewer.setClickable({ chain: data.chain_id, resi: site.pdb_res }, true, () => {
      if (typeof state.setTriggerValue === "function") {
        state.setTriggerValue("clicked_pos_b", site.pos_b);
      }
    });
    viewer.setHoverable(
      { chain: data.chain_id, resi: site.pdb_res },
      true,
      () => showSiteInspector(state.inspectorEl, site, true),
      () => showDefaultFocusedInspector(state, state.pendingData || data)
    );
  }

  // Multi-selected comparison sites: vivid gold + gold dashed Cb-Cb cylinder
  if (data.compared && data.compared.length > 0) {
    for (const c of data.compared) {
      const [cx, cy, cz] = c.xyz;
      viewer.addStyle(
        { chain: data.chain_id, resi: c.pdb_res },
        {
          stick: { color: "#FFD54F", radius: 0.26 },
          sphere: { color: "#FFD54F", scale: 0.30 },
        }
      );
      viewer.addCylinder({
        start: { x: ax, y: ay, z: az },
        end: { x: cx, y: cy, z: cz },
        radius: 0.075,
        dashed: true,
        color: "#FFD54F",
      });
      const star = c.exp_is_rescue ? " ★" : "";
      viewer.addLabel(`Compare: ${c.label}${star}`, {
        position: { x: cx, y: cy, z: cz },
        backgroundColor: "#F59E0B",
        fontColor: "#0e1117",
        fontSize: 11.5,
        backgroundOpacity: 0.94,
      });
      viewer.addLabel(`${c.cb_dist.toFixed(2)} Å`, {
        position: { x: (ax + cx) / 2, y: (ay + cy) / 2, z: (az + cz) / 2 },
        backgroundColor: "#422006",
        fontColor: "#FEF08A",
        fontSize: 10.5,
        backgroundOpacity: 0.9,
      });
    }
  }

  // Focused 2nd-shell candidate: vivid green (or mode color) + white dashed Cb-Cb cylinder
  if (data.focused) {
    const f = data.focused;
    const focusedSite = data.second_shell_sites.find((s) => s.pos_b === f.pos_b);
    const focusColor =
      data.color_mode === "rank"
        ? "#00E676"
        : (focusedSite && focusedSite.display_color) || "#00E676";
    viewer.addStyle(
      { chain: data.chain_id, resi: f.pdb_res },
      {
        stick: { color: focusColor, radius: 0.30 },
        sphere: { color: focusColor, scale: 0.34 },
      }
    );
    const [bx, by, bz] = f.xyz;
    viewer.addCylinder({
      start: { x: ax, y: ay, z: az },
      end: { x: bx, y: by, z: bz },
      radius: 0.09,
      dashed: true,
      color: "#ECEFF1",
    });
    const star = f.exp_is_rescue ? " ★" : "";
    const advTag = f.n_advantageous > 1 ? ` (+${f.n_advantageous} adv)` : "";
    viewer.addLabel(`2nd-shell: ${f.label}${advTag}${star}`, {
      position: { x: bx, y: by, z: bz },
      backgroundColor: "#009E73",
      fontColor: "white",
      fontSize: 12,
      backgroundOpacity: 0.94,
    });
    viewer.addLabel(`${f.cb_dist.toFixed(2)} Å`, {
      position: { x: (ax + bx) / 2, y: (ay + by) / 2, z: (az + bz) / 2 },
      backgroundColor: "#263238",
      fontColor: "#ECEFF1",
      fontSize: 11,
      backgroundOpacity: 0.9,
    });
  }

  // Render all other 1st-shell amino acids simultaneously (soft coral) so the full 1st-shell ring is visible
  const fsSites = data.first_shell_sites || [];
  if (data.show_all_first_shell && fsSites.length > 0) {
    for (const fsSite of fsSites) {
      if (fsSite.is_active) continue;
      viewer.addStyle(
        { chain: data.chain_id, resi: fsSite.pdb_res },
        {
          stick: { color: "#FF8A65", radius: 0.19 },
          sphere: { color: "#FF8A65", scale: 0.22 },
        }
      );
      if (data.show_all_labels && fsSite.xyz) {
        viewer.addLabel(`1st: ${fsSite.site_label}`, {
          position: { x: fsSite.xyz[0], y: fsSite.xyz[1], z: fsSite.xyz[2] },
          backgroundColor: "#4A1C1A",
          fontColor: "#FFCCBC",
          fontSize: 10,
          backgroundOpacity: 0.84,
        });
      }
      viewer.setHoverable(
        { chain: data.chain_id, resi: fsSite.pdb_res },
        true,
        () => showFirstShellInspector(state.inspectorEl, fsSite, data.first_shell),
        () => showDefaultFocusedInspector(state, state.pendingData || data)
      );
      if (fsSite.best_query_label) {
        viewer.setClickable({ chain: data.chain_id, resi: fsSite.pdb_res }, true, () => {
          if (typeof state.setTriggerValue === "function") {
            state.setTriggerValue("clicked_first_shell_mut", fsSite.best_query_label);
          }
        });
      }
    }
  }

  // Active deleterious 1st-shell query mutation: bold crimson red + hover card
  const activeFsSite = fsSites.find((s) => s.is_active) || {
    pos_a: data.first_shell.pos_a,
    site_label: data.first_shell.label,
    n_deleterious: 1,
    total_2nd_rescues: 0,
    top_deleterious: [],
    is_active: true,
  };
  viewer.addStyle(
    { chain: data.chain_id, resi: data.first_shell.pdb_res },
    {
      stick: { color: "#FF3B30", radius: 0.30 },
      sphere: { color: "#FF3B30", scale: 0.34 },
    }
  );
  viewer.setHoverable(
    { chain: data.chain_id, resi: data.first_shell.pdb_res },
    true,
    () => showFirstShellInspector(state.inspectorEl, activeFsSite, data.first_shell),
    () => showDefaultFocusedInspector(state, state.pendingData || data)
  );
  viewer.addLabel(`1st-shell: ${data.first_shell.label}`, {
    position: { x: ax, y: ay, z: az },
    backgroundColor: "#D62728",
    fontColor: "white",
    fontSize: 12,
    backgroundOpacity: 0.94,
  });

  // Translucent pocket surface toggled lazily (only rebuilt when toggled or PDB changes)
  const wantSurface = Boolean(data.show_surface);
  if (wantSurface !== state.surfaceActive) {
    viewer.removeAllSurfaces();
    if (wantSurface && window.$3Dmol) {
      const pocketResi = [
        data.first_shell.pdb_res,
        ...data.second_shell_sites.map((s) => s.pdb_res),
        ...(data.catalytic_pdb_resi || []),
      ];
      viewer.addSurface(
        window.$3Dmol.SurfaceType.VDW,
        { opacity: 0.22, color: "#B0BEC5" },
        { chain: data.chain_id, resi: pocketResi }
      );
    }
    state.surfaceActive = wantSurface;
  }

  // Gentle auto-spin toggle
  viewer.spin(data.spin_enabled ? "y" : false, 0.35);

  // Camera: initial PDB load frames all sites; explicit Recenter animates; otherwise keep camera!
  if (pdbChanged) {
    viewer.zoomTo(buildFocusSelection(data, true));
    viewer.zoom(0.80);
    state.lastRecenterSeq = data.recenter_seq;
  } else if (data.recenter_seq !== state.lastRecenterSeq) {
    viewer.zoomTo(buildFocusSelection(data, false), 350);
    state.lastRecenterSeq = data.recenter_seq;
  }

  viewer.render();

  const nFirst = data.show_all_first_shell && data.first_shell_sites ? data.first_shell_sites.length : 1;
  const nSites = data.second_shell_sites ? data.second_shell_sites.length : 0;
  const nAdvSites = data.second_shell_sites
    ? data.second_shell_sites.filter((s) => (s.n_advantageous || 0) > 0).length
    : 0;
  const nCmp = data.compared ? data.compared.length : 0;
  const cmpNote = nCmp > 0 ? ` • +${nCmp} compared` : "";
  if (state.statusEl) {
    state.statusEl.classList.remove("fp-error");
    state.statusEl.textContent = `${data.pdb_name} • ${nFirst} 1st-shell • ${nSites} 2nd-shell (${nAdvSites} beneficial)${cmpNote}`;
  }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const stageEl = parentElement.querySelector(".fp-mol-stage");
  const canvasEl = parentElement.querySelector(".fp-mol-canvas");
  const statusEl = parentElement.querySelector(".fp-mol-status");
  const inspectorEl = parentElement.querySelector(".fp-mol-inspector");
  const zoomInBtn = parentElement.querySelector(".fp-zoom-in");
  const zoomOutBtn = parentElement.querySelector(".fp-zoom-out");
  if (!canvasEl || !stageEl) return;

  const CAMERA_Z = 150.0;
  const MIN_DIST = 12.0;
  const MAX_DIST = 260.0;

  function applyClampedZoom(viewer, scaleFactor) {
    if (!viewer) return;
    const view = viewer.getView();
    const curDist = Math.max(1.0, CAMERA_Z - view[3]);
    const nextDist = Math.max(MIN_DIST, Math.min(MAX_DIST, curDist * scaleFactor));
    view[3] = CAMERA_Z - nextDist;
    viewer.setView(view);
    viewer.render();
  }

  let state = INSTANCES.get(parentElement);
  if (!state) {
    state = {
      viewer: null,
      loadedPdbKey: null,
      lastRecenterSeq: null,
      surfaceActive: false,
      pendingData: data,
      setTriggerValue,
      stageEl,
      statusEl,
      inspectorEl,
      disposed: false,
      resizeObserver: null,
      onWheelCapture: null,
    };
    INSTANCES.set(parentElement, state);

    // Always-on monotonic wheel zoom that bypasses 3Dmol v3's 600*d/(d+600) singularity
    const onWheelCapture = (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!state.viewer) return;
      let dy = Number(e.deltaY) || 0;
      if (e.deltaMode === 1) dy *= 16;
      else if (e.deltaMode === 2) dy *= 120;
      if (dy === 0) return;
      // Smoothly saturated, strictly monotonic zoom factor (never flips sign or resets camera)
      const step = Math.tanh(dy / 140.0) * 0.16;
      const scaleFactor = Math.exp(step);
      applyClampedZoom(state.viewer, scaleFactor);
    };
    state.onWheelCapture = onWheelCapture;
    stageEl.addEventListener("wheel", onWheelCapture, { capture: true, passive: false });

    if (zoomInBtn) {
      zoomInBtn.onclick = () => applyClampedZoom(state.viewer, 0.84);
    }
    if (zoomOutBtn) {
      zoomOutBtn.onclick = () => applyClampedZoom(state.viewer, 1.19);
    }

    ensure3Dmol()
      .then(($3Dmol) => {
        if (state.disposed) return;
        state.viewer = $3Dmol.createViewer(canvasEl, {
          backgroundColor: "0x0e1117",
          antialias: true,
        });
        if (typeof state.viewer.setZoomLimits === "function") {
          state.viewer.setZoomLimits(MIN_DIST, MAX_DIST);
        }
        if (typeof ResizeObserver !== "undefined") {
          state.resizeObserver = new ResizeObserver(() => {
            if (state.viewer && !state.disposed) {
              state.viewer.resize();
              state.viewer.render();
            }
          });
          state.resizeObserver.observe(canvasEl);
        }
        applyScene(state, state.pendingData);
      })
      .catch((err) => {
        if (state.statusEl) {
          state.statusEl.classList.add("fp-error");
          state.statusEl.textContent = `3Dmol.js load error: ${err.message}`;
        }
      });
  } else {
    state.pendingData = data;
    state.setTriggerValue = setTriggerValue;
    state.statusEl = statusEl;
    state.inspectorEl = inspectorEl;
    if (state.viewer) {
      applyScene(state, data);
    }
  }

  return () => {
    const current = INSTANCES.get(parentElement);
    if (!current) return;
    current.disposed = true;
    if (current.stageEl && current.onWheelCapture) {
      current.stageEl.removeEventListener("wheel", current.onWheelCapture, { capture: true });
    }
    if (current.resizeObserver) {
      current.resizeObserver.disconnect();
    }
    if (current.viewer) {
      try {
        current.viewer.spin(false);
        current.viewer.clear();
      } catch (_err) {
        // Ignore WebGL cleanup errors on unmount
      }
      current.viewer = null;
    }
    INSTANCES.delete(parentElement);
  };
}
"""

_PERSISTENT_MOL_VIEWER = st.components.v2.component(
    "fp_mutpred_mol3d_viewer",
    html=_VIEWER_HTML,
    css=_VIEWER_CSS,
    js=_VIEWER_JS,
    isolate_styles=False,
)


def render_persistent_mol3d_viewer(
    payload: Dict[str, Any],
    *,
    key: str = "mol3d_viewer",
    on_clicked_pos_b_change: Optional[Callable[..., None]] = None,
    on_clicked_first_shell_mut_change: Optional[Callable[..., None]] = None,
) -> Any:
    """Mount or update the persistent 3Dmol.js viewer in place."""
    if on_clicked_pos_b_change is None:
        on_clicked_pos_b_change = lambda: None
    if on_clicked_first_shell_mut_change is None:
        on_clicked_first_shell_mut_change = lambda: None
    return _PERSISTENT_MOL_VIEWER(
        key=key,
        data=payload,
        on_clicked_pos_b_change=on_clicked_pos_b_change,
        on_clicked_first_shell_mut_change=on_clicked_first_shell_mut_change,
    )
