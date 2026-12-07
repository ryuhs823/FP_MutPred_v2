# AGENTS.md — First-to-Second Shell Epistasis & Compensatory Rescue Benchmark

## 1. Project Overview

This repository implements a reproducible machine learning benchmark and predictive pipeline for **first-to-second shell epistasis** in enzyme active sites and protein–protein binding interfaces. Given a deleterious first-shell mutation, the goal is to predict non-additive pairwise epistasis ($\Delta_{\text{epi}}$) and rank candidate second-shell mutations most likely to restore function (**compensatory rescues**).

* **Target Environment:** Local macOS (Apple Silicon `mps` or CPU fallback), Python 3.10+.
* **Core Datasets:**
  1. **CTX-M-14 $\beta$-Lactamase** (`Palzkill-Lab/CTXM_epistasis`): Systematic double mutants across active-site and surrounding positions, measured on **ampicillin** and **cefotaxime**.
  2. **TrpB Combinatorial Landscape** (Johnston et al. 2024, CaltechDATA `doi:10.22002/h5rah-5z170`): $20^4$ (160,000-variant) active-site/second-shell fitness landscape.
  3. **GB1 Binding Interface** (Olson et al. 2014, MaveDB `urn:mavedb:00000105-a-1` / ProteinGym, PDB `1FCC`): 56-residue IgG Fc binding domain with 1,045 single mutants and ~536,000 double mutants, enabling cross-protein transfer evaluation from catalytic pockets to a binding interface.

## 2. Operating Rules & Guardrails

1. **Strict Step-by-Step Execution:** Follow the Execution Order in Section 8 sequentially. **Pause after Step 1** and report dataset row counts, shell assignments, rescue counts, and 3 sample rows per CSV before running any feature extraction or training.
2. **Real Data Only for Benchmarks:** Synthetic fixtures may be used strictly inside `tests/` for fast unit tests. Never populate `results/`, `README.md`, or `app/demo.py` with synthetic numbers.
3. **Zero-Leakage Guarantee:** All splitters in `src/splits.py` must pass `pytest` leakage checks before any model is trained.
4. **Disk Caching for ESM-2:** Extract frozen ESM-2 residue embeddings once on the WT + single mutants only (not all double-mutant combinations) and cache them to `data/cache/*.pt`. Downstream models must load cached tensors rather than recomputing embeddings per epoch.
5. **Reproducibility:** Set fixed random seeds (`seed=42`) across Python, NumPy, PyTorch, and LightGBM.

## 3. Repository Layout

```
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── data/
│   ├── raw/                  # Downloaded CTX-M-14, TrpB, GB1, and wild-type PDB files
│   ├── processed/            # Standardized CSVs (ctxm14_amp.csv, ctxm14_ctx.csv, trpb.csv, gb1.csv)
│   └── cache/                # Cached ESM-2 embeddings (.pt) and 3D geometry tables
├── src/
│   ├── __init__.py
│   ├── data_utils.py         # Download, PDB 3D shell annotation, epistasis & rescue labels
│   ├── splits.py             # Zero-leakage splitters (random, held_out_pairs, held_out_rescue, lopo)
│   ├── features.py           # Frozen ESM-2 delta embeddings + 3D pairwise structural features
│   ├── models.py             # Additive, Zero-Shot ESM-2, LightGBM, PyTorch Interaction Net
│   └── metrics.py            # Spearman rho, RMSE, AUROC, AUPRC, Top-K Rescue Hit Rate
├── scripts/
│   ├── prepare_data.py       # Step 1 CLI: fetch raw files, annotate shells, save processed CSVs
│   ├── cache_embeddings.py   # Step 3 CLI: extract and cache ESM-2 embeddings
│   └── run_benchmark.py      # Step 5 CLI: train all models + ablations + LOPO, save metrics & plots
├── tests/
│   └── test_pipeline.py      # Unit tests for shell annotation, epistasis math, and split leakage
├── results/
│   ├── tables/               # benchmark_metrics.csv, ablation_metrics.csv, lopo_metrics.csv
│   ├── figures/              # Publication-ready PNG/SVG plots
│   └── checkpoints/          # Saved PyTorch & LightGBM weights for the demo app
└── app/
    └── demo.py               # 1-page Streamlit app for 2nd-shell rescue recommendation
```

## 4. Standardized Data Schema & Quantitative Definitions

### Processed CSV Columns (`data/processed/*.csv`)

Every processed dataset (`ctxm14_amp.csv`, `ctxm14_ctx.csv`, `trpb.csv`, `gb1.csv`) must share the following columns:

| Column | Type | Description |
| :--- | :--- | :--- |
| `dataset` | `str` | `ctxm14_amp`, `ctxm14_ctx`, `trpb`, or `gb1` |
| `pos_a`, `pos_b` | `int` | 1-indexed residue positions in the wild-type sequence (`pos_a < pos_b` or `pos_a` = 1st shell) |
| `wt_a`, `wt_b` | `str` | Wild-type single-letter amino acids |
| `mut_a`, `mut_b` | `str` | Mutant single-letter amino acids |
| `shell_a`, `shell_b` | `str` | `1st` ($< 5.0\text{ \AA}$), `2nd` ($5.0\text{--}9.0\text{ \AA}$), or `distal` ($> 9.0\text{ \AA}$) |
| `shell_pair` | `str` | Sorted shell pair label (`1st-1st`, `1st-2nd`, `2nd-2nd`, etc.) |
| `y_wt` | `float` | Wild-type fitness score |
| `y_a`, `y_b` | `float` | Single-mutant fitness scores |
| `y_ab` | `float` | Double-mutant fitness score |
| `delta_epi` | `float` | Pairwise epistasis: $\Delta_{\text{epi}} = y_{AB} - (y_A + y_B - y_{\text{WT}})$ |
| `is_rescue` | `int` | `1` if deleterious 1st-shell mutant ($y_A < \tau_{\text{del}}$) is restored ($y_{AB} > \tau_{\text{rescue}}$ and $\Delta_{\text{epi}} > 0$), else `0` |

### 3D Shell Annotation & Filtering (`src/data_utils.py`)

* Fetch wild-type crystal structures from RCSB PDB (verify exact sequence alignment between DMS numbering and PDB residue numbering before computing distances):
  * **CTX-M-14 & TrpB:** Compute each residue's minimum heavy-atom distance to the catalytic residues / bound ligand using BioPython (`Bio.PDB`).
  * **GB1 (`1FCC`):** Compute each GB1 residue's minimum heavy-atom distance to the bound IgG Fc partner chain.
* Assign shells: **1st shell** ($< 5.0\text{ \AA}$), **2nd shell** ($5.0\text{--}9.0\text{ \AA}$), **distal** ($> 9.0\text{ \AA}$).
* **GB1 Compute Cap:** Filter `gb1.csv` to pairs involving at least one 1st- or 2nd-shell residue (or take a deterministic stratified 50,000-pair subset retaining 100% of compensatory rescues) so training stays fast on Apple Silicon.

## 5. Zero-Leakage Splits (`src/splits.py`)

Implement four deterministic splits (`seed=42`):

1. **`random`**: 80/10/10 train/val/test split (reference baseline).
2. **`held_out_pairs` (CTX-M-14 & GB1)**: Train on 70% of unique residue position pairs `(pos_a, pos_b)`; validate on 15%; test on the remaining 15% of unseen position pairs (stratified so `1st-2nd` shell pairs are represented in test). Assert zero overlap of `(pos_a, pos_b)` between train and test.
3. **`held_out_rescue` (CTX-M-14, TrpB & GB1)**: Hold out specific deleterious 1st-shell single mutations `(pos_a, mut_a)` completely from double-mutant training, then evaluate whether the model ranks their true 2nd-shell rescue partners at the top.
4. **`lopo` (Leave-One-Protein-Out Cross-Protein Transfer)**: Train on two proteins (e.g., CTX-M-14 + TrpB) and evaluate zero-shot on the held-out third protein (e.g., GB1), repeating for each target protein (normalize fitness / $\Delta_{\text{epi}}$ per dataset via $z$-scoring during multi-protein training).

## 6. Features, Models & Controlled Ablations

### Feature Representation (`src/features.py`)

* **Sequence Embeddings:** Frozen `esm2_t12_35M_UR50D` residue embeddings extracted once for WT + single mutants. Compute mutation difference vectors $\Delta h_i = h_i^{\text{mut}} - h_i^{\text{WT}}$ at `pos_a` and `pos_b`.
* **3D Pairwise Geometry:** $C_\beta\text{--}C_\beta$ distance ($C_\alpha$ for Glycine), minimum heavy-atom distance between `pos_a` and `pos_b`, each residue's distance to the catalytic center / binding interface, one-hot `shell_pair`, and wild-type SASA.

### Models (`src/models.py`)

Evaluate all models on identical splits:

1. **Additive Baseline:** $\hat{y}_{AB} = y_A + y_B - y_{\text{WT}}$ ($\hat{\Delta}_{\text{epi}} = 0$).
2. **Zero-Shot ESM-2 Baseline:** Masked marginal log-likelihood ratio sum from ESM-2 (no supervised fitting).
3. **Tabular Baseline (LightGBM):** One-hot amino-acid encodings + physicochemical deltas ($\Delta\text{volume}, \Delta\text{charge}, \Delta\text{hydropathy}$) + 3D distance features.
4. **Primary Model — PyTorch Pairwise Interaction Network:**
   * Projects $\Delta h_A$ and $\Delta h_B$ to $d = 64$ with LayerNorm + Dropout ($0.2$).
   * Fuses projected embeddings with the 3D pairwise geometry vector via a bilinear or single-head cross-attention interaction block.
   * Outputs $\hat{\Delta}_{\text{epi}}$, with $\hat{y}_{AB} = (y_A + y_B - y_{\text{WT}}) + \hat{\Delta}_{\text{epi}}$.
   * Train with AdamW, Huber/MSE loss, and early stopping on validation Spearman $\rho$.
5. **Required Ablation:** Train and evaluate the PyTorch model **without** 3D structural features (`seq_only`) vs. **with** 3D structural features (`seq_plus_3d`).

## 7. Metrics & Deliverables

* **Regression Metrics:** Spearman rank correlation ($\rho$) and RMSE on both $y_{AB}$ and $\Delta_{\text{epi}}$.
* **Rescue Ranking Metrics:** AUROC, AUPRC, **Top-5 Rescue Hit Rate**, and **Top-10 Rescue Hit Rate**.
* **Required Figures (`results/figures/`):**
  1. Model comparison bar/dot plot (Spearman $\rho$ across `random`, `held_out_pairs`, `held_out_rescue`, and `lopo`).
  2. Ablation plot (`seq_only` vs. `seq_plus_3d` on unseen 1st–2nd shell pairs).
  3. Top-$K$ compensatory rescue hit-rate curve across CTX-M-14, TrpB, and GB1.
  4. CTX-M-14 substrate shift scatter plot (ampicillin vs. cefotaxime $\Delta_{\text{epi}}$).
* **Streamlit Demo (`app/demo.py`):** 1-page interactive app where a user selects a dataset (`CTX-M-14`, `TrpB`, or `GB1`) and a deleterious 1st-shell mutation, and views the top-ranked 2nd-shell rescue mutations, predicted $\hat{\Delta}_{\text{epi}}$, 3D distance to the active site / interface, and (for CTX-M-14) ampicillin vs. cefotaxime rescue comparison.

## 8. Execution Order

1. **Step 1 — Data Ingestion & 3D Shell Annotation:** Initialize `pyproject.toml`, implement `src/data_utils.py` and `scripts/prepare_data.py`, fetch CTX-M-14, TrpB, GB1 (Olson 2014), and WT PDBs (including `1FCC` for GB1), and build `data/processed/*.csv`. **STOP HERE and report row counts, shell breakdowns, rescue counts, and 3 sample rows per CSV for user approval.**
2. **Step 2 — Splits & Unit Tests:** Implement `src/splits.py` (including `lopo`) and `tests/test_pipeline.py`. Run `pytest` and confirm all zero-leakage and epistasis math tests pass.
3. **Step 3 — Feature & Embedding Caching:** Implement `src/features.py` and `scripts/cache_embeddings.py`. Cache frozen ESM-2 embeddings (WT + single mutants) and 3D pairwise geometry features.
4. **Step 4 — Baselines:** Implement Additive, Zero-Shot ESM-2, and LightGBM baselines in `src/models.py` and verify metrics.
5. **Step 5 — PyTorch Interaction Model, Ablation & LOPO:** Implement the PyTorch Pairwise Interaction Network (`seq_only` and `seq_plus_3d`) and run `scripts/run_benchmark.py` across all splits including `lopo`.
6. **Step 6 — Figures & Results Tables:** Export `results/tables/benchmark_metrics.csv`, `ablation_metrics.csv`, `lopo_metrics.csv`, and all 4 figures to `results/figures/`.
7. **Step 7 — Streamlit Demo:** Build `app/demo.py` wired to the saved checkpoints in `results/checkpoints/`.
8. **Step 8 — Documentation:** Update `README.md` with setup instructions, final benchmark tables, embedded figures, and limitations.