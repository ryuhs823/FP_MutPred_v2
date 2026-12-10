# FP_MutPred — First-to-Second Shell Epistasis & Compensatory Rescue Benchmark

**Author:** Hyunsoo Ryu *(Individual Project)*

A reproducible machine learning benchmark, 3D-structure-aware PyTorch interaction model, and interactive full-PDB virtual screening app for **first-to-second shell epistasis** across enzyme active sites and protein–protein binding interfaces.

---

## 1. The Gap in Drug Discovery & Development

Modern protein therapeutics, enzyme biocatalysts, and drug-target resistance studies all hinge on understanding **pairwise epistasis**—how a mutation outside the immediate binding pocket alters the functional effect of a mutation right inside it:

* **Antimicrobial Resistance Evolution (`CTX-M-14` $\beta$-Lactamase):** Clinical resistance to next-generation $\beta$-lactam antibiotics (e.g., switching from ampicillin to cefotaxime) frequently arises when an active-site (`1st-shell`) mutation changes substrate specificity at the cost of stability or activity, and a nearby **`2nd-shell` compensatory mutation** ($5.0\text{--}9.0\text{ \AA}$) restores catalytic efficiency.
* **Oncogenic Signaling & Drug-Target Interfaces (`KRAS–RAF1`):** KRAS is one of the most intensively targeted oncogenes in cancer drug discovery; mutations across its effector-binding interface remodel RAF1 binding through non-additive allosteric and second-shell interactions.
* **Biologics & Antibody-Domain Engineering (`GB1–IgG Fc`):** Affinity maturation of therapeutic binding scaffolds requires tuning interfacial contacts without destabilizing the fold—often relying on second-shell buttressing substitutions to rescue deleterious first-shell changes.
* **Biocatalysis (`TrpB`):** Engineering enzymes for non-native pharmaceutical synthesis routinely stalls at deleterious active-site mutations that require second-shell rescues to traverse evolutionary fitness valleys.

### Why Existing Computational Methods Fall Short
1. **Additive baselines fail on rescues:** Assuming $\hat{y}_{AB} = y_A + y_B - y_{\text{WT}}$ ($\Delta_{\text{epi}} = 0$) systematically misses sign-epistatic compensatory rescues where a second-shell mutation restores a broken first-shell mutant.
2. **Unsupervised protein language models miss pairwise & substrate-specific epistasis:** Zero-shot PLM log-likelihood ratios (e.g., ESM-2 LLR sums) are additive across sites and cannot predict assay- or ligand-specific rescues (e.g., zero-shot $\rho = 0.005$ on GB1).
3. **Experimental and physics bottlenecks:** Exhaustive double-mutant deep mutational scanning (DMS) scales quadratically ($O(L^2 \cdot 19^2)$), while full atomic MD / Rosetta repacking is too slow to screen every second-shell combination interactively.
4. **Lack of leakage-free multi-protein benchmarks:** Existing epistasis evaluations rarely separate *unseen residue contacts* (`held_out_pairs`), *unseen deleterious first-shell mutants* (`held_out_rescue`), and *completely unseen protein folds* (`lopo`).

**Scope:** `FP_MutPred` directly targets this gap as a **known-site epistatic rescue and 2nd-shell tuning framework** (given a known active-site or binding-interface PDB structure and a deleterious 1st-shell mutation, predict $\Delta_{\text{epi}}$ and rank 2nd-shell rescue substitutions). It is not a *de novo* binding-site finder.

---

## 2. High-Level Technical Approach & System Overview

![FP_MutPred High-Level Technical Overview and Multimodal Architecture](results/figures/fig0_pipeline_overview.png)

`FP_MutPred` combines **frozen protein language model embeddings** with **explicit 3D crystal-structure geometry** inside a lightweight, reproducible PyTorch architecture:

1. **Standardized 3D-Annotated Corpus:** Aligns five real DMS double-mutant assays across four protein families (`CTX-M-14 Amp/Ctx`, `TrpB`, `GB1`, `KRAS–RAF1`; 166,058 standardized double mutants) to wild-type crystal structures (`1YLT`, `8VHH`, `1FCC`, `6VJJ`) via BioPython to classify residues into `1st` ($<5.0\text{ \AA}$), `2nd` ($5.0\text{--}9.0\text{ \AA}$), and `distal` ($>9.0\text{ \AA}$) shells.
2. **Fast Disk-Cached Multimodal Representations:** Extracts frozen `esm2_t12_35M_UR50D` single-mutant delta embeddings ($\Delta h_i = h_i^{\text{mut}} - h_i^{\text{WT}}$) **once** on WT + single mutants only (4,138 single mutants in 35.3s on Apple Silicon) alongside a 12-dim 3D pairwise structural geometry vector ($C_\beta\text{--}C_\beta$ distance, min heavy-atom distance, active-site/interface distances, WT SASA, shell-pair encoding).
3. **Structure-Gated Pairwise Interaction Network:** Learns a residual epistasis predictor $\hat{\Delta}_{\text{epi}}$ via weight-shared embedding projections, bilinear + Hadamard + $|\Delta z|$ interactions, and **FiLM-style 3D geometry gating**, predicting $\hat{y}_{AB} = (y_A + y_B - y_{\text{WT}}) + \hat{\Delta}_{\text{epi}}$. For cross-protein zero-shot transfer (`lopo`), a bounded `SaturatingMonotonicGlobalEpistasis` block separates universal assay floor/ceiling saturation from local structural interactions.
4. **Zero-Leakage Evaluation & Full-PDB Virtual Screening:** Verifies zero data leakage across four generalization splits via automated `pytest` checks (22 tests) and deploys saved checkpoints into an interactive **Streamlit v2 + 3Dmol.js** application supporting **Full-PDB Virtual 2nd-Shell Screening** across every 2nd-shell PDB residue $\times$ all 19 amino acids (2,641 total candidates) with color-coded `Measured` / `Novel pair` / `Novel site` provenance.

---

## 3. Detailed Method & Implementation

### 3.1 Datasets, 3D Shell Annotation & Quantitative Definitions

The benchmark spans **five standardized datasets across four protein families**—two enzyme active sites (CTX-M-14 $\beta$-lactamase on ampicillin & cefotaxime; TrpB) and two protein–protein binding interfaces (GB1–IgG Fc; KRAS–RAF1 RBD).

All datasets are referenced to wild-type ($y_{\text{WT}} = 0.0$) on a log-fitness scale so that multiplicative non-epistatic fitness corresponds to exact additivity:

$$\Delta_{\text{epi}} = y_{AB} - (y_A + y_B - y_{\text{WT}})$$

* **Enzyme & GB1 scale (`ctxm14_amp`, `ctxm14_ctx`, `trpb`, `gb1`):** Standardized $\log_{10}$ relative-to-WT fitness scale ($y = \log_{10}((W + 10^{-3}) / (W_{\text{WT}} + 10^{-3}))$ for linear relative fitness $W$ in TrpB and GB1). A double mutant is labeled as a **compensatory rescue** (`is_rescue = 1`) when a deleterious 1st-shell mutation ($y_A < \tau_{\text{del}} = -0.30$, i.e. $>50\%$ loss of WT activity) is restored ($y_{AB} > \tau_{\text{rescue}} = -0.15$, i.e. $>70.8\%$ of WT) with positive epistasis ($\Delta_{\text{epi}} > 0$).
* **KRAS–RAF1 scale (`kras_raf1`):** DiMSum log-ratio bindingPCA fitness scores from Weng et al. (*Nature* 2024, blocks 1–3; WT $= 0.0$, stop codons $\approx -1.0$), with single-mutant lookups strictly within-block and boundary overlaps deduplicated by lowest SE. Because bindingPCA spans $[-1, 0]$, `kras_raf1` uses a scale-aware partial rescue criterion ($y_A < -0.30$, $y_{AB} > -0.50$, $y_{AB} - y_A \ge 0.10$, and $\Delta_{\text{epi}} > 0$). Disordered C-terminal tail residues beyond `6VJJ` (`pos > 167`) are excluded.

Wild-type crystal structures are fetched from RCSB PDB and sequence-aligned to DMS numbering via BioPython (`Bio.PDB`) before computing minimum heavy-atom distances (`1st`: $<5.0\text{ \AA}$, `2nd`: $5.0\text{--}9.0\text{ \AA}$, `distal`: $>9.0\text{ \AA}$):

| Dataset | Source | WT PDB (Reference) | Processed Rows | Unique Pairs | Shell-Pair Breakdown | Total Rescues (`1st-2nd`) |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `ctxm14_amp` | Palzkill Lab (`CTXM_epistasis`, Ampicillin) | `1YLT` Chain A (Catalytic quartet S70/K73/S130/E166) | 46,930 | 130 | 22,382 `1st-1st` / 12,274 `1st-2nd` / 8,664 `1st-distal` / 3,610 other | 188 (51) |
| `ctxm14_ctx` | Palzkill Lab (`CTXM_epistasis`, Cefotaxime) | `1YLT` Chain A (Catalytic quartet S70/K73/S130/E166) | 46,930 | 130 | 22,382 `1st-1st` / 12,274 `1st-2nd` / 8,664 `1st-distal` / 3,610 other | 76 (34) |
| `trpb` | Johnston et al. 2024 (`Tm9D8*`, `doi:10.22002/h5rah-5z170`) | `8VHH` Chain A (Bound `PLP` cofactor) | 2,166 | 6 | 361 `1st-1st` / 722 `1st-2nd` / 722 `1st-distal` / 361 `2nd-distal` | 30 (20) |
| `gb1` | Olson et al. 2014 (`urn:mavedb:00000105-a-1`) | `1FCC` Chain C vs. IgG-Fc Chain A (pos `p` $\to$ `p+1`) | 50,000\* | 1,365 | 5,756 `1st-1st` / 14,011 `1st-2nd` / 10,484 `1st-distal` / 19,749 other | 678 (372) |
| `kras_raf1` | Weng et al. 2024 (`urn:mavedb:00000115-a-22/-25/-24`) | `6VJJ` Chain A vs. RAF1 RBD Chain B (pos `1..167`) | 20,032 | 1,239 | 303 `1st-1st` / 1,991 `1st-2nd` / 3,073 `1st-distal` / 14,665 other | 28 (13) |

*\*GB1 compute cap: filtered out `distal-distal` pairs, retained 100% of compensatory rescues (678/678), and deterministically stratified non-rescues by `shell_pair` (`seed=42`) to 50,000 rows.*

---

### 3.2 Zero-Leakage Splits (`src/splits.py`, `seed=42`)
1. **`random`**: Stratified 80/10/10 reference baseline across all 5 datasets.
2. **`held_out_pairs`** (CTX-M-14, GB1 & KRAS–RAF1): 70/15/15 split over canonical unordered position pairs `(min(pos_a, pos_b), max(pos_a, pos_b))`, stratified by `(shell_pair, pair_has_rescue)`. Zero pair overlap across splits.
3. **`held_out_rescue`** (all 5 datasets): 70/15/15 split over unique deleterious 1st-shell single mutations `(pos_a, mut_a)`, stratified by rescue tier. Cross-slot rows containing held-out mutations in `(pos_b, mut_b)` are excluded from training, guaranteeing zero mutation leakage in either slot.
4. **`lopo` (Leave-One-Protein-Out)**: Zero-shot cross-protein transfer across all **four** protein families (`ctxm14`, `trpb`, `gb1`, `kras`). `ctxm14_amp` and `ctxm14_ctx` are always held out together so CTX-M-14 never leaks across substrates. Targets and single-mutant inputs are normalized per dataset by each assay's zero-leakage **single-mutant floor span** (`|q_0.02(y_single - y_WT)|`, mapping WT $\to 0$ and dead floor $\to -1$ strictly from `y_a, y_b, y_wt` without ever touching double-mutant labels), with protein-family balanced sample weights so small landscapes (TrpB) contribute equally to large ones (CTX-M-14, GB1).

### 3.3 Features, Models & Full-PDB Virtual Screening (`src/features.py`, `src/models.py`)
* **Disk-Cached Frozen ESM-2 Embeddings:** `facebook/esm2_t12_35M_UR50D` (480-dim) is run once on WT + single mutants only (**4,138 single mutants** across all 4 proteins: 323 CTX-M-14, 76 TrpB, 1,045 GB1, 2,694 KRAS; **35.3s total** on Apple Silicon `mps`) to cache $\Delta h_i = h_i^{\text{mut}} - h_i^{\text{WT}}$ and masked marginal log-likelihood ratios to `data/cache/*.pt`.
* **12-Dim 3D Pairwise Geometry:** $C_\beta\text{--}C_\beta$ distance ($C_\alpha$ for Gly), minimum heavy-atom pair distance, active-site/interface distances (`dist_site_a`, `dist_site_b`), monomer WT Shrake-Rupley SASA (`sasa_a`, `sasa_b`), and 6 one-hot `shell_pair` indicators (z-standardized on continuous indices `0..5` using training-split statistics only).
* **Evaluated Models:**
  1. **Additive Baseline:** $\hat{y}_{AB} = y_A + y_B - y_{\text{WT}}$ ($\hat{\Delta}_{\text{epi}} = 0$).
  2. **Zero-Shot ESM-2:** Unsupervised masked marginal LLR sum ($\text{LLR}_A + \text{LLR}_B$).
  3. **LightGBM:** Gradient-boosted trees on 98 tabular features (80 one-hot AA + 6 physicochemical deltas + 12 3D geometry), augmented in LOPO with 5 floor-normalized single-mutant global-epistasis features under positive `monotone_constraints`.
  4. **PyTorch Pairwise Interaction Network (`pytorch_seq_only` vs. `pytorch_seq_plus_3d`):** Weight-shared projection ($\Delta h \to d=64$ within-protein / $d=32$ LOPO, `LayerNorm`, `GELU`, `Dropout(0.2)`), bilinear + Hadamard + $|\Delta z|$ interaction block, optional 3D structural encoder with learned FiLM-style interaction gating (`seq_plus_3d`), trained with `AdamW`, `HuberLoss`, and early stopping on validation Spearman $\rho$. In LOPO, a bounded **Saturating Monotonic Global Epistasis** block (`SaturatingMonotonicGlobalEpistasis`) + 9-dim biophysical complementarity encoder decomposes cross-protein epistasis into universal monotonic floor/ceiling saturation plus a 3D/ESM-2 pairwise residual.
* **Full-PDB Virtual 2nd-Shell Screening (`scripts/cache_virtual_screen.py`):** Pre-caches frozen ESM-2 delta embeddings and 1st–2nd shell 3D geometry for **every 2nd-shell position in each crystal structure $\times$ all 19 mutant amino acids** (`data/cache/*_virtual_2nd_shell.pt`, leaving benchmark caches untouched): **817** muts (43 sites) for CTX-M-14, **893** (47 sites) for TrpB, **399** (21 sites) for GB1, and **532** (28 sites) for KRAS–RAF1. Candidates carry explicit provenance (`Measured`, `Novel pair` using real measured $y_B$, or `Novel site` using direct model $\hat{\Delta}_{\text{epi}}$ + ESM-2 LLR-calibrated $y_B$ proxy) and can be ranked by either `Pred ŷ_AB` or purely by `Pred Δ_epi`.

---

## 4. Setup & Instructions to Run or Use the Tool

Tested on macOS (Apple Silicon `mps` with automatic CPU fallback) and Python 3.12 (`>=3.10`).

### Environment Installation
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

### Quick Start: Launch the Interactive Rescue Recommender & Virtual Screener
All processed datasets, cached embeddings (including full-PDB virtual 2nd-shell caches), and trained checkpoints are included or reproducible via the commands below. To launch the interactive 3D app directly:
```bash
.venv/bin/streamlit run app/demo.py
```

### Full End-to-End Reproduction Pipeline
```bash
# Step 1: Download raw DMS files & wild-type PDBs, annotate 3D shells, build data/processed/*.csv
.venv/bin/python scripts/prepare_data.py

# Step 2: Run zero-leakage, epistasis math, PDB alignment, virtual-screen, and AppTest checks (22 tests)
.venv/bin/pytest -v

# Step 3: Extract & disk-cache frozen ESM-2 delta embeddings + 3D pairwise geometry
.venv/bin/python scripts/cache_embeddings.py

# Step 3b (for Virtual Screen mode): Pre-cache ALL PDB 2nd-shell positions x 19 AAs
.venv/bin/python scripts/cache_virtual_screen.py

# Step 4 (optional standalone): Run Additive, Zero-Shot ESM-2, and LightGBM baselines only
.venv/bin/python scripts/run_baselines.py

# Step 5: Train & evaluate all 5 models across all 4 splits (random, held_out_pairs, held_out_rescue, lopo)
.venv/bin/python scripts/run_benchmark.py

# Step 6: Export final CSV tables (results/tables/) and 300-DPI PNG/SVG figures (results/figures/)
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/generate_overview_figure.py

# Step 7: Launch interactive Streamlit v2 + 3Dmol.js + ECharts 2nd-shell rescue recommender
.venv/bin/streamlit run app/demo.py
```

---

## 5. Final Benchmark & Ablation Results

Full 95-row benchmark metrics are in [`results/tables/benchmark_metrics.csv`](results/tables/benchmark_metrics.csv), controlled 3D ablations (38 rows across `all_pairs` and `unseen_1st_2nd`) in [`results/tables/ablation_metrics.csv`](results/tables/ablation_metrics.csv) (with per-model `1st-2nd` breakdowns in [`results/tables/ablation_1st2nd.csv`](results/tables/ablation_1st2nd.csv)), 4-protein LOPO cross-protein metrics (25 rows) in [`results/tables/lopo_metrics.csv`](results/tables/lopo_metrics.csv), and Top-$K$ curves in [`results/tables/topk_curves.csv`](results/tables/topk_curves.csv). Rescue ranking metrics (AUROC, AUPRC, Top-$K$ Hit Rate) are evaluated strictly on the deleterious 1st-shell candidate pool (`shell_a == "1st"` and `y_a < -0.30`). Bold values mark the best score across all 5 evaluated models for each `(dataset, split)`.

### 5.1 Model Comparison Across Generalization Regimes

![Model Comparison Across Generalization Regimes](results/figures/fig1_model_comparison.png)

#### In-Distribution (`random`) & Unseen Position Pairs (`held_out_pairs`)

| Dataset | Split | Model | $\rho(y_{AB})$ | RMSE($y_{AB}$) | $\rho(\Delta_{\text{epi}})$ | AUROC | AUPRC | Top-5 Hit | Top-10 Hit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctxm14_amp` | `random` | `additive` | 0.8546 | 1.5387 | 0.0000 | 0.9409 | 0.0655 | 0.8462 | **1.0000** |
| `ctxm14_amp` | `random` | `zero_shot_esm2` | 0.2933 | — | 0.0000 | 0.6134 | 0.0169 | 0.4615 | 0.5385 |
| `ctxm14_amp` | `random` | `lightgbm` | 0.9188 | 0.5143 | 0.9167 | 0.9774 | 0.4641 | 0.9231 | **1.0000** |
| `ctxm14_amp` | `random` | `pytorch_seq_only` | 0.9260 | 0.4872 | **0.9303** | 0.9834 | **0.5249** | **1.0000** | **1.0000** |
| `ctxm14_amp` | `random` | `pytorch_seq_plus_3d` | **0.9268** | **0.4867** | 0.9296 | **0.9870** | 0.4650 | **1.0000** | **1.0000** |
| `ctxm14_ctx` | `random` | `lightgbm` | 0.8788 | 0.5027 | 0.9122 | 0.9755 | 0.0649 | **1.0000** | **1.0000** |
| `ctxm14_ctx` | `random` | `pytorch_seq_plus_3d` | **0.8933** | **0.4691** | **0.9263** | **0.9819** | **0.0799** | **1.0000** | **1.0000** |
| `trpb` | `random` | `lightgbm` | **0.7741** | **0.4724** | 0.7671 | 0.9620 | 0.5556 | **1.0000** | **1.0000** |
| `trpb` | `random` | `pytorch_seq_only` | 0.7582 | 0.4869 | **0.7736** | **0.9799** | **0.5778** | **1.0000** | **1.0000** |
| `trpb` | `random` | `pytorch_seq_plus_3d` | 0.7416 | 0.5010 | 0.7585 | 0.9597 | 0.4833 | **1.0000** | **1.0000** |
| `gb1` | `random` | `lightgbm` | 0.9602 | 0.3273 | 0.5308 | 0.9935 | 0.8427 | **1.0000** | **1.0000** |
| `gb1` | `random` | `pytorch_seq_only` | **0.9608** | **0.3011** | **0.6007** | 0.9938 | **0.8536** | **1.0000** | **1.0000** |
| `gb1` | `random` | `pytorch_seq_plus_3d` | 0.9603 | 0.3060 | 0.5874 | **0.9951** | 0.8361 | **1.0000** | **1.0000** |
| `kras_raf1` | `random` | `additive` | 0.9378 | 0.2407 | 0.0000 | **0.9427** | 0.2079 | **0.6667** | **0.6667** |
| `kras_raf1` | `random` | `lightgbm` | 0.9483 | 0.1191 | **0.6768** | 0.9267 | 0.2386 | **0.6667** | **0.6667** |
| `kras_raf1` | `random` | `pytorch_seq_only` | **0.9501** | **0.1103** | 0.6761 | 0.9301 | 0.2675 | **0.6667** | **0.6667** |
| `kras_raf1` | `random` | `pytorch_seq_plus_3d` | 0.9470 | 0.1149 | 0.6689 | 0.9233 | 0.1831 | **0.6667** | **0.6667** |
| `ctxm14_amp` | `held_out_pairs` | `lightgbm` | 0.7701 | 1.1453 | **0.6031** | 0.8324 | 0.0122 | **0.7000** | **1.0000** |
| `ctxm14_amp` | `held_out_pairs` | `pytorch_seq_only` | 0.7572 | 1.1248 | 0.5665 | 0.8906 | 0.0192 | **0.7000** | 0.9000 |
| `ctxm14_amp` | `held_out_pairs` | `pytorch_seq_plus_3d` | 0.7321 | **1.0881** | 0.5834 | 0.8633 | 0.0230 | **0.7000** | **1.0000** |
| `ctxm14_ctx` | `held_out_pairs` | `lightgbm` | 0.7699 | 1.1355 | 0.4219 | **0.9694** | 0.0451 | 0.1000 | **0.4000** |
| `ctxm14_ctx` | `held_out_pairs` | `pytorch_seq_only` | 0.7530 | 1.1245 | 0.5007 | 0.9654 | 0.0460 | **0.3000** | 0.3000 |
| `ctxm14_ctx` | `held_out_pairs` | `pytorch_seq_plus_3d` | 0.7496 | **1.0924** | **0.5200** | 0.9661 | **0.0474** | 0.2000 | **0.4000** |
| `gb1` | `held_out_pairs` | `lightgbm` | 0.9443 | 0.3852 | 0.4367 | **0.9420** | 0.6943 | **1.0000** | **1.0000** |
| `gb1` | `held_out_pairs` | `pytorch_seq_only` | 0.9465 | 0.3308 | 0.5462 | 0.9072 | 0.6827 | 0.8966 | **1.0000** |
| `gb1` | `held_out_pairs` | `pytorch_seq_plus_3d` | **0.9481** | **0.3261** | **0.5684** | 0.9304 | **0.7234** | 0.9655 | **1.0000** |
| `kras_raf1` | `held_out_pairs` | `lightgbm` | 0.9361 | 0.1538 | 0.5243 | **0.7260** | **0.0626** | **0.7500** | **0.7500** |
| `kras_raf1` | `held_out_pairs` | `pytorch_seq_only` | **0.9423** | **0.1202** | 0.5436 | 0.6473 | 0.0501 | **0.7500** | **0.7500** |
| `kras_raf1` | `held_out_pairs` | `pytorch_seq_plus_3d` | 0.9408 | 0.1234 | **0.5530** | 0.7247 | 0.0585 | **0.7500** | **0.7500** |

#### Unseen Deleterious 1st-Shell Mutations (`held_out_rescue`)

| Dataset | Split | Model | $\rho(y_{AB})$ | RMSE($y_{AB}$) | $\rho(\Delta_{\text{epi}})$ | AUROC | AUPRC | Top-5 Hit | Top-10 Hit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctxm14_amp` | `held_out_rescue` | `additive` | **0.8398** | 1.6430 | 0.0000 | 0.9600 | 0.0784 | 0.6250 | **0.7500** |
| `ctxm14_amp` | `held_out_rescue` | `lightgbm` | 0.8167 | **0.7504** | 0.8153 | 0.9766 | 0.4165 | 0.6250 | **0.7500** |
| `ctxm14_amp` | `held_out_rescue` | `pytorch_seq_only` | 0.7868 | 0.7844 | 0.8193 | 0.9696 | 0.4021 | 0.5000 | 0.6250 |
| `ctxm14_amp` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.7932 | 0.7711 | **0.8280** | **0.9804** | **0.4378** | **0.7500** | **0.7500** |
| `ctxm14_ctx` | `held_out_rescue` | `lightgbm` | 0.7759 | **0.7062** | 0.7938 | 0.9481 | **0.0252** | **0.5000** | **0.6667** |
| `ctxm14_ctx` | `held_out_rescue` | `pytorch_seq_only` | 0.7713 | 0.7182 | **0.7995** | 0.9123 | 0.0148 | 0.3333 | 0.5000 |
| `ctxm14_ctx` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.7746 | 0.7258 | 0.7959 | **0.9513** | 0.0245 | 0.3333 | **0.6667** |
| `trpb` | `held_out_rescue` | `additive` | **0.4086** | 0.9960 | 0.0000 | 0.9271 | **0.5861** | 0.5000 | 0.5000 |
| `trpb` | `held_out_rescue` | `lightgbm` | 0.3349 | **0.8029** | 0.3741 | 0.9211 | 0.1490 | **1.0000** | **1.0000** |
| `trpb` | `held_out_rescue` | `pytorch_seq_only` | 0.3167 | 0.8459 | 0.3342 | 0.9177 | 0.3925 | **1.0000** | **1.0000** |
| `trpb` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.2578 | 0.8887 | **0.4454** | 0.9452 | 0.1917 | **1.0000** | **1.0000** |
| `gb1` | `held_out_rescue` | `additive` | 0.6981 | 0.7007 | 0.0000 | 0.9775 | 0.7414 | 0.8182 | 0.8182 |
| `gb1` | `held_out_rescue` | `lightgbm` | 0.7040 | 0.4173 | 0.6063 | 0.9919 | 0.8678 | 0.9091 | **1.0000** |
| `gb1` | `held_out_rescue` | `pytorch_seq_only` | 0.7086 | 0.3987 | 0.6518 | **0.9932** | 0.8945 | 0.9091 | **1.0000** |
| `gb1` | `held_out_rescue` | `pytorch_seq_plus_3d` | **0.7131** | **0.3821** | **0.6678** | 0.9917 | **0.8960** | **1.0000** | **1.0000** |
| `kras_raf1` | `held_out_rescue` | `additive` | 0.8627 | 0.3458 | 0.0000 | 0.8165 | 0.1289 | **1.0000** | **1.0000** |
| `kras_raf1` | `held_out_rescue` | `lightgbm` | **0.8709** | **0.1451** | **0.8062** | 0.8346 | 0.1407 | **1.0000** | **1.0000** |
| `kras_raf1` | `held_out_rescue` | `pytorch_seq_only` | 0.8487 | 0.1740 | 0.7762 | 0.8346 | 0.1479 | **1.0000** | **1.0000** |
| `kras_raf1` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.8575 | 0.1615 | 0.7752 | **0.8359** | 0.1492 | **1.0000** | **1.0000** |

#### Leave-One-Protein-Out Zero-Shot Cross-Protein Transfer (`lopo`, 4-Protein Corpus)

| Target Dataset | Split | Model | $\rho(y_{AB})$ | RMSE($y_{AB}$) | $\rho(\Delta_{\text{epi}})$ | AUROC | AUPRC | Top-5 Hit | Top-10 Hit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctxm14_amp` | `lopo` | `additive` | 0.8559 | 1.5512 | 0.0000 | 0.9474 | 0.0618 | **0.5273** | 0.6000 |
| `ctxm14_amp` | `lopo` | `lightgbm` | 0.8057 | **0.8010** | 0.7831 | 0.9466 | 0.0624 | 0.5091 | 0.5818 |
| `ctxm14_amp` | `lopo` | `pytorch_seq_only` | **0.8564** | 0.8219 | **0.8323** | 0.9491 | 0.0677 | 0.4909 | 0.6182 |
| `ctxm14_amp` | `lopo` | `pytorch_seq_plus_3d` | 0.8408 | 0.8048 | 0.8036 | **0.9494** | **0.0941** | **0.5273** | **0.6364** |
| `ctxm14_ctx` | `lopo` | `additive` | **0.7883** | 1.7353 | 0.0000 | **0.9539** | 0.0264 | **0.5122** | 0.6341 |
| `ctxm14_ctx` | `lopo` | `lightgbm` | 0.6802 | **0.7697** | 0.8013 | 0.9481 | **0.0269** | 0.4878 | 0.6585 |
| `ctxm14_ctx` | `lopo` | `pytorch_seq_only` | 0.7836 | 0.8208 | **0.8255** | 0.9525 | 0.0262 | 0.4878 | **0.7073** |
| `ctxm14_ctx` | `lopo` | `pytorch_seq_plus_3d` | 0.7539 | 0.8137 | 0.7803 | 0.9455 | 0.0258 | 0.4634 | 0.6585 |
| `trpb` | `lopo` | `additive` | **0.6876** | 0.9316 | 0.0000 | 0.9509 | 0.3851 | 0.4286 | 0.4286 |
| `trpb` | `lopo` | `lightgbm` | 0.6675 | 0.7759 | 0.5258 | 0.9440 | 0.2395 | 0.4286 | 0.5714 |
| `trpb` | `lopo` | `pytorch_seq_only` | 0.6652 | **0.7116** | **0.5992** | **0.9632** | **0.3873** | 0.4286 | 0.8571 |
| `trpb` | `lopo` | `pytorch_seq_plus_3d` | 0.6671 | 0.7267 | 0.5892 | 0.9551 | 0.2812 | 0.2857 | 0.7143 |
| `gb1` | `lopo` | `additive` | **0.9461** | 0.5090 | 0.0000 | **0.9716** | **0.7267** | **0.8406** | 0.8406 |
| `gb1` | `lopo` | `lightgbm` | 0.9368 | 0.4263 | **0.2180** | 0.9588 | 0.4941 | 0.7971 | **0.8696** |
| `gb1` | `lopo` | `pytorch_seq_only` | 0.9406 | **0.4167** | 0.1843 | 0.9638 | 0.6111 | 0.8261 | 0.8551 |
| `gb1` | `lopo` | `pytorch_seq_plus_3d` | 0.9406 | 0.4173 | 0.2042 | 0.9671 | 0.6403 | **0.8406** | 0.8551 |
| `kras_raf1` | `lopo` | `additive` | **0.9389** | 0.2365 | 0.0000 | **0.8460** | 0.0662 | **0.9286** | **0.9286** |
| `kras_raf1` | `lopo` | `lightgbm` | 0.9222 | 0.1441 | 0.3506 | 0.8121 | 0.0501 | **0.9286** | **0.9286** |
| `kras_raf1` | `lopo` | `pytorch_seq_only` | 0.9276 | 0.1363 | 0.4219 | 0.8253 | 0.0548 | 0.7857 | 0.8571 |
| `kras_raf1` | `lopo` | `pytorch_seq_plus_3d` | 0.9290 | **0.1347** | **0.4393** | 0.8436 | 0.0544 | 0.8571 | 0.8571 |

*(Note: `zero_shot_esm2` achieves the highest Hit@5/Hit@10 on `trpb` LOPO at `0.8571`/`1.0000` and highest AUPRC on `kras_raf1` LOPO at `0.0796`; see [`results/tables/lopo_metrics.csv`](results/tables/lopo_metrics.csv) for all 25 rows.)*

---

### 5.2 Controlled 3D Structural Geometry Ablation (`seq_only` vs. `seq_plus_3d`)

![Controlled 3D Structural Geometry Ablation](results/figures/fig2_ablation_3d_geometry.png)

| Scope | Dataset | Split | `seq_only` $\rho(\Delta_{\text{epi}})$ | `seq_plus_3d` $\rho(\Delta_{\text{epi}})$ | $\Delta\rho(\Delta_{\text{epi}})$ | $\Delta\text{RMSE}$ (lower is better) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Unseen `1st-2nd` | `ctxm14_amp` | `held_out_pairs` | 0.5993 | **0.6411** | **+0.0418** | **-0.0725** |
| Unseen `1st-2nd` | `ctxm14_ctx` | `held_out_pairs` | 0.3421 | **0.4217** | **+0.0795** | **-0.1066** |
| Unseen `1st-2nd` | `gb1` | `held_out_pairs` | **0.5569** | 0.5479 | -0.0090 | +0.0081 |
| Unseen `1st-2nd` | `kras_raf1` | `held_out_pairs` | 0.6304 | **0.6485** | **+0.0181** | +0.0008 |
| Unseen `1st-2nd` | `ctxm14_amp` | `held_out_rescue` | 0.8217 | **0.8326** | **+0.0109** | **-0.0161** |
| Unseen `1st-2nd` | `ctxm14_ctx` | `held_out_rescue` | 0.8188 | **0.8360** | **+0.0172** | **-0.0350** |
| Unseen `1st-2nd` | `trpb` | `held_out_rescue` | 0.1885 | **0.2464** | **+0.0578** | +0.0611 |
| Unseen `1st-2nd` | `gb1` | `held_out_rescue` | 0.6232 | **0.6248** | **+0.0016** | **-0.0032** |
| Unseen `1st-2nd` | `kras_raf1` | `held_out_rescue` | 0.8275 | **0.8661** | **+0.0386** | **-0.0339** |
| All Pairs (LOPO) | `ctxm14_amp` | `lopo` | **0.8323** | 0.8036 | -0.0286 | **-0.0171** |
| All Pairs (LOPO) | `ctxm14_ctx` | `lopo` | **0.8255** | 0.7803 | -0.0452 | **-0.0071** |
| All Pairs (LOPO) | `trpb` | `lopo` | **0.5992** | 0.5892 | -0.0100 | +0.0150 |
| All Pairs (LOPO) | `gb1` | `lopo` | 0.1843 | **0.2042** | **+0.0198** | +0.0006 |
| All Pairs (LOPO) | `kras_raf1` | `lopo` | 0.4219 | **0.4393** | **+0.0174** | **-0.0016** |

Adding 3D structural geometry lifts $\rho(\Delta_{\text{epi}})$ on **8 of 9** within-protein unseen `1st-2nd` shell-pair benchmarks, improves cross-protein LOPO $\rho(\Delta_{\text{epi}})$ on both protein–protein binding interfaces (`gb1` `+0.0198`, `kras_raf1` `+0.0174`), and lowers LOPO RMSE on **3 of 5** targets (`ctxm14_amp`, `ctxm14_ctx`, `kras_raf1`), while floor-normalized monotonic global epistasis cuts zero-shot LOPO RMSE by **18–53% below the Additive baseline across all 5 targets**.

---

### 5.3 Top-$K$ Compensatory Rescue Hit-Rate Curves

![Top-K Compensatory Rescue Hit-Rate Curves](results/figures/fig3_topk_rescue_curves.png)

On unseen deleterious 1st-shell mutations (`held_out_rescue`), `pytorch_seq_plus_3d` achieves **100% Hit@5** on GB1, TrpB, and KRAS–RAF1, and **75% Hit@5** on CTX-M-14 Ampicillin (outperforming `pytorch_seq_only` at 50% and LightGBM/Additive at 62.5%).

---

### 5.4 CTX-M-14 Substrate Shift: Second-Shell Epistasis Rewiring

![CTX-M-14 Substrate Shift](results/figures/fig4_ctxm14_substrate_shift.png)

Across 46,930 matched CTX-M-14 double mutants measured on ampicillin vs. cefotaxime (Pearson $r = 0.700$, Spearman $\rho = 0.673$), **only 15 compensatory rescues are shared**, whereas **173 are ampicillin-specific** and **61 are cefotaxime-specific**. Second-shell interactions (`2nd-2nd` median shift `1.15`, `1st-2nd` median `0.89`) rewire **$>2\times$ more strongly** across substrates than core `1st-1st` pairs (`0.43`)—vividly illustrated at the exact same 1st–2nd pair by **`Y105W + N106Q`** (cefotaxime-only rescue) vs. **`Y105W + N106Y`** (ampicillin-only rescue).

---

## 6. Interactive Streamlit v2 Application & Virtual Screening (`app/demo.py`)

Launch with `.venv/bin/streamlit run app/demo.py`. The app is wired directly to the saved checkpoints in `results/checkpoints/`, cached ESM-2 + 3D geometry tables in `data/cache/`, and exported benchmark CSVs in `results/tables/`:

* **Two-Tab Workspace:**
  1. **Rescue Recommender:** Select any of the 5 datasets (`CTX-M-14 Amp`, `CTX-M-14 Ctx`, `TrpB`, `GB1`, `KRAS–RAF1`), model (`PyTorch ESM-2 + 3D` or `LightGBM`), and deleterious 1st-shell mutation to inspect top-ranked 2nd-shell rescue candidates, predicted vs. experimental $\Delta_{\text{epi}}$ and $y_{AB}$, 3D active-site/interface distances, per-position 19-AA epistasis profiles, and (for CTX-M-14) interactive Ampicillin vs. Cefotaxime substrate-rewiring comparisons.
  2. **Benchmark & Ablations Explorer:** Interactive Apache ECharts views (`app/charts.py`) of model comparisons, 3D geometry ablations, LOPO transfer, and Top-$K$ rescue curves backed by `results/tables/*.csv`.
* **Full-PDB Virtual 2nd-Shell Screening Mode:** Switch **2nd-shell candidate pool** in the sidebar to **Virtual screen (all 19 AAs)** to scan every 2nd-shell residue in the crystal structure $\times$ all 19 mutant amino acids, toggle **Rank virtual candidates by** (`Pred ŷ_AB` vs. pure `Pred Δ_epi`), or filter to **Show novel untested pairs only**. Real and virtual candidates are consistently color-coded and text-badged across the 3D viewer, hover inspector, tables, and ECharts bars: **Emerald** = `Measured` (Real DMS), **Sky Blue** = `Novel pair` (untested double, real measured $y_B$), and **Violet** = `Novel site` (untested PDB 2nd-shell site with ESM-2 LLR-calibrated $y_B$).
* **Persistent 3Dmol.js Structure Viewer (`app/mol3d_viewer.py`):** Full-width 3D crystal structure viewer with bound ligands/partners (`7K2Y` Ampicillin/AIX, `4PM5` Cefotaxime/CE3, `8VHH` PLP, `1FCC` IgG-Fc, `6VJJ` RAF1 RBD), site-grouped 2nd-shell coloring (`Rank`, `Pred Δ_epi`, `Real vs. Virtual`, `Substrate`), simultaneous 1st-shell residue display with hover inspection and click-to-switch, side-by-side residue mutation inspector, and monotonic clamped wheel/button zoom.
* **Shareable Deep Links, Exports & Dual Theme:** Selections (`dataset`, `model`, `screen_mode`, `rank_by`, `mut`, `top_k`) sync to URL query parameters, ranked tables and benchmark metrics support one-click CSV download, and `.streamlit/config.toml` provides dual light/dark theming.

---

## 7. Repository Structure

```text
.
├── AGENTS.md                         # Project specification and operating guardrails
├── README.md                         # Documentation, benchmark tables, and figures
├── pyproject.toml                    # Dependencies and pytest configuration
├── .streamlit/
│   └── config.toml                   # Custom light/dark theme configuration for the v2 app
├── data/
│   ├── raw/                          # Downloaded DMS files & wild-type PDBs (1YLT, 4PM5, 7K2Y, 8VHH, 1FCC, 6VJJ)
│   ├── processed/                    # Standardized CSVs (ctxm14_amp, ctxm14_ctx, trpb, gb1, kras_raf1)
│   └── cache/                        # Disk-cached ESM-2 single-mutant delta tensors, 3D geometry & virtual 2nd-shell caches
├── src/
│   ├── __init__.py
│   ├── data_utils.py                 # Download, BioPython PDB shell annotation, epistasis & rescue labels
│   ├── splits.py                     # Zero-leakage splitters (random, held_out_pairs, held_out_rescue, lopo)
│   ├── features.py                   # Frozen ESM-2 delta embeddings, masked LLRs, 3D geometry, SASA & virtual caches
│   ├── models.py                     # Additive, Zero-Shot ESM-2, LightGBM, PyTorch Pairwise Interaction Net
│   └── metrics.py                    # Spearman rho, RMSE, AUROC, AUPRC, Top-K Rescue Hit Rate
├── scripts/
│   ├── prepare_data.py               # Step 1 CLI: raw ingestion & 3D shell annotation
│   ├── cache_embeddings.py           # Step 3 CLI: frozen ESM-2 + 3D geometry caching
│   ├── cache_virtual_screen.py       # Step 3b CLI: full-PDB 2nd-shell x 19 AA virtual-screen cache builder
│   ├── run_baselines.py              # Step 4 CLI: baseline evaluation
│   ├── run_benchmark.py              # Step 5 CLI: full benchmark + ablations + LOPO + checkpoints
│   ├── generate_figures.py           # Step 6 CLI: export tables & 300-DPI PNG/SVG figures (fig1–fig4)
│   ├── generate_overview_figure.py   # High-level technical overview diagram generator (fig0)
│   ├── generate_reports.py           # Optional Word (.docx) technical report generator (EN & KO)
│   └── generate_presentation.py      # Optional 16:9 PowerPoint (.pptx) deck generator
├── models/                           # Saved per-split PyTorch & LightGBM checkpoints
├── results/
│   ├── baselines.csv                 # Step 4 baseline results
│   ├── benchmark_summary.csv         # Step 5 full 95-row combined benchmark summary
│   ├── tables/                       # benchmark_metrics, ablation_metrics, ablation_1st2nd, lopo_metrics, topk_curves
│   ├── figures/                      # Publication PNG (300 DPI) & SVG figures (fig0–fig4)
│   └── checkpoints/                  # Saved PyTorch & LightGBM weights wired to the Streamlit app
├── app/
│   ├── demo.py                       # Streamlit v2 2nd-shell rescue recommender, virtual screener & benchmark explorer
│   ├── charts.py                     # Interactive Apache ECharts option builders (with Real vs. Virtual coloring)
│   └── mol3d_viewer.py               # Persistent 3Dmol.js viewer & side-by-side residue inspector
└── tests/
    ├── test_pipeline.py              # Unit tests for shell math, features, metrics, models, virtual screen & AppTest
    └── test_splits.py                # Strict zero-leakage split verification tests
```

---

## 8. Limitations & Future Work

1. **LOPO Cross-Protein Transfer — Global vs. Specific Epistasis:** Zero-leakage single-mutant floor normalization + bounded monotonic global epistasis dramatically improves zero-shot LOPO transfer across all 5 targets—lifting PyTorch $\rho(\Delta_{\text{epi}})$ to `0.804` (`ctxm14_amp`), `0.780` (`ctxm14_ctx`), `0.589` (`trpb`), `0.439` (`kras_raf1`), and `0.204` (`gb1`), and cutting RMSE by **18–53% below the Additive baseline on all 5 targets**. However, much of this zero-shot gain comes from universal global epistasis (floor/ceiling saturation); predicting **fold-specific local structural epistasis** on an unseen protein (especially on small binding domains like GB1 where $\rho(\Delta_{\text{epi}}) = 0.204$ and overall $\rho(y_{AB})$ remains near the additive ceiling) will require training across a much broader multi-protein DMS corpus (e.g., 15–30+ ProteinGym multi-mutant assays) with structure-conditioned inverse-folding embeddings (`ESM-IF1`, `ProteinMPNN`, or `ThermoMPNN`).
2. **Assay Scale Heterogeneity Across Proteins:** While CTX-M-14, TrpB, and GB1 share a common $\log_{10}$ relative-to-WT scale ($\tau_{\text{rescue}} = -0.15$), KRAS–RAF1 DiMSum bindingPCA scores are normalized per block with stop codons near $-1.0$ and therefore use a scale-aware partial rescue cutoff ($y_{AB} > -0.50$, gain $\ge +0.10$). Additionally, KRAS residues beyond position 167 (disordered C-terminal tail absent from `6VJJ`) are excluded from 3D analysis.
3. **Static Wild-Type Crystal Structures:** 3D features are computed on static wild-type crystal structures (`1YLT`, `8VHH`, `1FCC`, `6VJJ`), which cannot directly capture mutant-induced loop rearrangements, water-network remodeling, or steric clash relief in double mutants. Incorporating fast side-chain repacking / $\Delta\Delta G$ predictors (FoldX, Rosetta, or ThermoMPNN) or equivariant 3D graph encoders is a natural next step.
4. **Substrate-Blind Features in CTX-M-14:** As Figure 4 demonstrates, second-shell rescues shift dramatically between ampicillin and cefotaxime (`Y105W + N106Q` vs. `Y105W + N106Y`). Currently, separate models are trained per substrate; conditioning on bound ligand geometry (e.g., ampicillin in `7K2Y` and cefotaxime in `4PM5`) would allow predicting substrate-specific rescue directly.
5. **Compact Frozen PLM & Single-Background TrpB Scope:** Using frozen `esm2_t12_35M_UR50D` keeps local Apple Silicon extraction fast (~35s for 4,138 single mutants), but larger language models (`esm2_t33_650M`, `ESM-3`) or inverse-folding embeddings (`ESM-IF1`, `ProteinMPNN`) may capture stronger structural-evolutionary couplings—especially on small binding domains like GB1 where 35M zero-shot LLR correlation is near zero. Similarly, TrpB is restricted to the 2,166 WT-referenced (`VFVS`) double mutants across 4 sites so single-mutant ESM-2 caching remains consistent; extending the pipeline to higher-order combinatorial backgrounds ($k \ge 3$) would unlock the full 160,000-variant landscape.
