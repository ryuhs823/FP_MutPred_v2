"""Persistent 3Dmol.js Custom Component v2 viewer for simultaneous residue inspection.

Registers a single ``st.components.v2.component`` at module import time so the
WebGL crystal-structure model loads once per PDB file and updates residue
highlights, coloring modes, hover tooltips, pocket surfaces, labels, and
multi-candidate distance cylinders in place without reloading the model or
resetting the camera.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from Bio.PDB import PDBParser

from src.data_utils import CTXM14_CATALYTIC_POSITIONS
from src.splits import DATASET_TO_PROTEIN

_SUBSTRATE_CLASS_COLORS: Dict[str, str] = {
    "Shared (Amp + Ctx)": "#00E676",
    "Amp-only": "#29B6F6",
    "Ctx-only": "#FF7043",
    "Non-rescue": "#90A4AE",
}

_EPI_RAMP_RGB: List[Tuple[int, int, int]] = [
    (59, 82, 139),    # low delta_epi (indigo-slate)
    (33, 145, 140),   # mid-low (teal)
    (94, 201, 98),    # mid-high (emerald)
    (253, 231, 37),   # high delta_epi (bright gold)
]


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
    ligand_cfg: Optional[Dict[str, Any]] = None,
    compared_indices: Optional[Sequence[int]] = None,
    color_mode: str = "rank",
    substrate_class_by_pos: Optional[Dict[int, str]] = None,
    all_first_shell_dms: Optional[Sequence[int]] = None,
    all_second_shell_dms: Optional[Sequence[int]] = None,
    show_all_labels: bool = True,
    show_all_distances: bool = False,
    show_surface: bool = False,
    show_all_shells: bool = False,
    spin_enabled: bool = False,
    recenter_seq: int = 0,
) -> Dict[str, Any]:
    """Build JSON payload describing the 1st-shell site, all Top-K 2nd-shell sites, and compare sites."""
    protein = DATASET_TO_PROTEIN[dataset_key]
    chain_id = str(meta["chain_id"])
    partner_chain_id = str(meta["partner_chain_id"]) if protein == "gb1" else None
    dms_to_pdb: Dict[int, int] = meta["dms_to_pdb_resnum"]

    lig_resn = str(ligand_cfg["ligand_resn"]) if ligand_cfg else ("PLP" if protein == "trpb" else None)
    pdb_cache = load_pdb_structure_cache(
        pdb_path_str=str(pdb_path),
        chain_id=chain_id,
        partner_chain_id=partner_chain_id,
        ligand_resn=lig_resn,
    )
    coords: Dict[int, List[float]] = pdb_cache["cb_ca_coords"]

    clamped_idx = max(0, min(int(focused_idx), len(top_df) - 1))
    insp = top_df.iloc[clamped_idx]
    focused_pos_b = int(insp["pos_b"])
    pdb_res_a = int(dms_to_pdb[pos_a])
    pdb_res_focused = int(dms_to_pdb[focused_pos_b])

    # Additional multi-selected comparison candidates (distinct positions from focused)
    compared_candidates: List[Dict[str, Any]] = []
    compared_pos_set = set()
    if compared_indices:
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

    # Aggregate Top-K candidates by unique 2nd-shell position so all sites render simultaneously
    grouped_sites: Dict[int, Dict[str, Any]] = {}
    for _, row in top_df.iterrows():
        pb = int(row["pos_b"])
        pdb_pb = int(dms_to_pdb[pb])
        if pdb_pb not in coords:
            continue
        rank_val = int(row["rank"])
        mut_label = str(row["rescue_mut"])
        is_res = int(row["exp_is_rescue"]) == 1
        pred_epi = float(row["pred_delta_epi"])
        if pb not in grouped_sites:
            sub_cls = substrate_class_by_pos.get(pb, "Non-rescue") if substrate_class_by_pos else None
            grouped_sites[pb] = {
                "pos_b": pb,
                "pdb_res": pdb_pb,
                "wt_b": str(row["wt_b"]),
                "best_rank": rank_val,
                "top_muts": [mut_label],
                "best_pred_delta_epi": pred_epi,
                "cb_dist": float(row["cb_dist_A"]),
                "dist_site_b": float(row["dist_site_b_A"]),
                "has_true_rescue": is_res,
                "substrate_class": sub_cls,
                "xyz": coords[pdb_pb],
                "is_focused": pb == focused_pos_b,
                "is_compared": pb in compared_pos_set,
            }
        else:
            site = grouped_sites[pb]
            if mut_label not in site["top_muts"]:
                site["top_muts"].append(mut_label)
            if pred_epi > float(site["best_pred_delta_epi"]):
                site["best_pred_delta_epi"] = pred_epi
            if is_res:
                site["has_true_rescue"] = True

    second_shell_sites: List[Dict[str, Any]] = sorted(
        grouped_sites.values(),
        key=lambda s: int(s["best_rank"]),
    )

    epi_vals = [float(s["best_pred_delta_epi"]) for s in second_shell_sites]
    epi_min = min(epi_vals) if epi_vals else 0.0
    epi_max = max(epi_vals) if epi_vals else 1.0

    effective_color_mode = color_mode if (color_mode != "substrate" or protein == "ctxm14") else "rank"
    for site in second_shell_sites:
        muts = site["top_muts"]
        star = " ★" if site["has_true_rescue"] else ""
        if len(muts) == 1:
            site["short_label"] = f"#{site['best_rank']} {muts[0]}{star}"
        else:
            site["short_label"] = f"#{site['best_rank']} {site['wt_b']}{site['pos_b']} ({len(muts)} muts){star}"
        site["epi_color"] = _interp_epi_hex(float(site["best_pred_delta_epi"]), epi_min, epi_max)
        sub_cls = site.get("substrate_class") or "Non-rescue"
        site["substrate_color"] = _SUBSTRATE_CLASS_COLORS.get(sub_cls, "#90A4AE")
        if effective_color_mode == "epistasis":
            site["display_color"] = site["epi_color"]
        elif effective_color_mode == "substrate":
            site["display_color"] = site["substrate_color"]
        else:
            site["display_color"] = "#81C784" if site["has_true_rescue"] else "#4DB6AC"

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
        "ligand": ligand_payload,
        "first_shell": {
            "pos_a": int(pos_a),
            "pdb_res": pdb_res_a,
            "label": f"{wt_a}{pos_a}{mut_a}",
            "xyz": coords[pdb_res_a],
        },
        "focused": {
            "rank": int(insp["rank"]),
            "pos_b": focused_pos_b,
            "pdb_res": pdb_res_focused,
            "label": str(insp["rescue_mut"]),
            "cb_dist": float(insp["cb_dist_A"]),
            "pred_delta_epi": float(insp["pred_delta_epi"]),
            "exp_is_rescue": int(insp["exp_is_rescue"]) == 1,
            "xyz": coords[pdb_res_focused],
        },
        "compared": compared_candidates,
        "second_shell_sites": second_shell_sites,
        "color_mode": effective_color_mode,
        "epi_range": [float(epi_min), float(epi_max)],
        "show_all_labels": bool(show_all_labels),
        "show_all_distances": bool(show_all_distances),
        "show_surface": bool(show_surface),
        "show_all_shells": bool(show_all_shells),
        "spin_enabled": bool(spin_enabled),
        "recenter_seq": int(recenter_seq),
    }


_VIEWER_HTML = """
<div class="fp-mol-viewer-shell">
  <div class="fp-mol-canvas" role="img" aria-label="Interactive 3D wild-type protein structure viewer"></div>
  <div class="fp-mol-hover-card" hidden></div>
  <div class="fp-mol-status" aria-live="polite">Loading 3D structure...</div>
</div>
"""

_VIEWER_CSS = """
.fp-mol-viewer-shell {
  position: relative;
  width: 100%;
  height: 465px;
  background: #0e1117;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  overflow: hidden;
  box-sizing: border-box;
}
.fp-mol-viewer-shell .fp-mol-canvas {
  position: relative;
  width: 100%;
  height: 100%;
}
.fp-mol-viewer-shell .fp-mol-hover-card {
  position: absolute;
  top: 10px;
  right: 10px;
  z-index: 25;
  max-width: 240px;
  padding: 8px 10px;
  border-radius: 6px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
  font-size: 11.5px;
  line-height: 1.4;
  color: #f1f5f9;
  background: rgba(15, 23, 42, 0.92);
  border: 1px solid rgba(148, 163, 184, 0.35);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
  pointer-events: none;
}
.fp-mol-viewer-shell .fp-mol-hover-title {
  font-weight: 700;
  color: #69f0ae;
  margin-bottom: 2px;
}
.fp-mol-viewer-shell .fp-mol-hover-meta {
  color: #cbd5e1;
}
.fp-mol-viewer-shell .fp-mol-status {
  position: absolute;
  left: 10px;
  bottom: 8px;
  z-index: 20;
  padding: 3px 8px;
  border-radius: 4px;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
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

function showHoverCard(hoverEl, site) {
  if (!hoverEl) return;
  hoverEl.textContent = "";
  const title = document.createElement("div");
  title.className = "fp-mol-hover-title";
  const star = site.has_true_rescue ? " ★ True Rescue" : "";
  title.textContent = `${site.wt_b}${site.pos_b} (Best #${site.best_rank})${star}`;

  const muts = document.createElement("div");
  muts.className = "fp-mol-hover-meta";
  const mutPreview = site.top_muts.slice(0, 4).join(", ") + (site.top_muts.length > 4 ? ", …" : "");
  muts.textContent = `Top-K muts: ${mutPreview}`;

  const metrics = document.createElement("div");
  metrics.className = "fp-mol-hover-meta";
  const sign = site.best_pred_delta_epi >= 0 ? "+" : "";
  metrics.textContent = `Best Δ̂_epi: ${sign}${site.best_pred_delta_epi.toFixed(3)} • Cβ–Cβ: ${site.cb_dist.toFixed(2)} Å`;

  hoverEl.appendChild(title);
  hoverEl.appendChild(muts);
  hoverEl.appendChild(metrics);

  if (site.substrate_class) {
    const sub = document.createElement("div");
    sub.className = "fp-mol-hover-meta";
    sub.textContent = `Substrate class: ${site.substrate_class}`;
    hoverEl.appendChild(sub);
  }
  hoverEl.hidden = false;
}

function hideHoverCard(hoverEl) {
  if (hoverEl) {
    hoverEl.hidden = true;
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
    state.loadedPdbKey = data.pdb_key;
    state.surfaceActive = false;
  } else {
    viewer.removeAllLabels();
    viewer.removeAllShapes();
    viewer.setClickable({}, false);
    viewer.setHoverable({}, false);
  }
  hideHoverCard(state.hoverEl);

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
  }

  const [ax, ay, az] = data.first_shell.xyz;

  // Render all Top-K 2nd-shell positions simultaneously
  for (const site of data.second_shell_sites) {
    if (!site.is_focused && !site.is_compared) {
      const siteColor = site.display_color || "#4DB6AC";
      viewer.addStyle(
        { chain: data.chain_id, resi: site.pdb_res },
        {
          stick: { color: siteColor, radius: 0.20 },
          sphere: { color: siteColor, scale: 0.24 },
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

    // Click and hover interactivity on all displayed 2nd-shell sites
    viewer.setClickable({ chain: data.chain_id, resi: site.pdb_res }, true, () => {
      if (typeof state.setTriggerValue === "function") {
        state.setTriggerValue("clicked_pos_b", site.pos_b);
      }
    });
    viewer.setHoverable(
      { chain: data.chain_id, resi: site.pdb_res },
      true,
      () => showHoverCard(state.hoverEl, site),
      () => hideHoverCard(state.hoverEl)
    );
  }

  // Multi-selected comparison candidates: vivid gold + gold dashed Cb-Cb cylinder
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
      viewer.addLabel(`#${c.rank} Compare: ${c.label}${star}`, {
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
    viewer.addLabel(`#${f.rank} 2nd-shell: ${f.label}${star}`, {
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

  // Deleterious 1st-shell mutation: bold red
  viewer.addStyle(
    { chain: data.chain_id, resi: data.first_shell.pdb_res },
    {
      stick: { color: "#FF3B30", radius: 0.30 },
      sphere: { color: "#FF3B30", scale: 0.34 },
    }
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

  const nSites = data.second_shell_sites ? data.second_shell_sites.length : 0;
  const nCmp = data.compared ? data.compared.length : 0;
  const cmpNote = nCmp > 0 ? ` • +${nCmp} compared` : "";
  if (state.statusEl) {
    state.statusEl.classList.remove("fp-error");
    state.statusEl.textContent = `${data.pdb_name} • ${nSites} 2nd-shell site${nSites === 1 ? "" : "s"}${cmpNote} • hover or click residue`;
  }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const canvasEl = parentElement.querySelector(".fp-mol-canvas");
  const statusEl = parentElement.querySelector(".fp-mol-status");
  const hoverEl = parentElement.querySelector(".fp-mol-hover-card");
  if (!canvasEl) return;

  let state = INSTANCES.get(parentElement);
  if (!state) {
    state = {
      viewer: null,
      loadedPdbKey: null,
      lastRecenterSeq: null,
      surfaceActive: false,
      pendingData: data,
      setTriggerValue,
      statusEl,
      hoverEl,
      disposed: false,
      resizeObserver: null,
    };
    INSTANCES.set(parentElement, state);

    ensure3Dmol()
      .then(($3Dmol) => {
        if (state.disposed) return;
        state.viewer = $3Dmol.createViewer(canvasEl, {
          backgroundColor: "0x0e1117",
          antialias: true,
        });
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
    state.hoverEl = hoverEl;
    if (state.viewer) {
      applyScene(state, data);
    }
  }

  return () => {
    const current = INSTANCES.get(parentElement);
    if (!current) return;
    current.disposed = true;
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
) -> Any:
    """Mount or update the persistent 3Dmol.js viewer in place."""
    if on_clicked_pos_b_change is None:
        on_clicked_pos_b_change = lambda: None
    return _PERSISTENT_MOL_VIEWER(
        key=key,
        data=payload,
        on_clicked_pos_b_change=on_clicked_pos_b_change,
    )
