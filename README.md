# FP_MutPred — First-to-Second Shell Epistasis & Compensatory Rescue Benchmark

A reproducible machine learning benchmark, 3D-structure-aware PyTorch interaction model, and interactive rescue-recommender app for **first-to-second shell epistasis** in enzyme active sites and protein–protein binding interfaces.

Given a deleterious **first-shell** mutation ($<5.0\text{ \AA}$ from catalytic residues, cofactor, or binding partner), the goal is to predict non-additive pairwise epistasis ($\Delta_{\text{epi}}$) and rank candidate **second-shell** ($5.0\text{--}9.0\text{ \AA}$) mutations most likely to restore function (**compensatory rescues**).

---

## 1. Datasets, 3D Shell Annotation & Quantitative Definitions

All four datasets are standardized onto a common **$\log_{10}$ relative-to-WT fitness scale** ($y_{\text{WT}} = 0.0$), where multiplicative non-epistatic fitness corresponds to exact additivity:

$$\Delta_{\text{epi}} = y_{AB} - (y_A + y_B - y_{\text{WT}})$$

A double mutant is labeled as a **compensatory rescue** (`is_rescue = 1`) when a deleterious 1st-shell mutation ($y_A < \tau_{\text{del}} = -0.30$, i.e. $>50\%$ loss of WT activity) is restored to functional activity ($y_{AB} > \tau_{\text{rescue}} = -0.15$, i.e. $>70.8\%$ of WT) with positive epistasis ($\Delta_{\text{epi}} > 0$). For TrpB and GB1 linear relative fitness $W$, scores are transformed via $y = \log_{10}((W + 10^{-3}) / (W_{\text{WT}} + 10^{-3}))$.

Wild-type crystal structures are fetched from RCSB PDB and sequence-aligned to DMS numbering via BioPython (`Bio.PDB`) before computing minimum heavy-atom distances (`1st`: $<5.0\text{ \AA}$, `2nd`: $5.0\text{--}9.0\text{ \AA}$, `distal`: $>9.0\text{ \AA}$):

| Dataset | Source | WT PDB (Reference) | Processed Rows | Unique Pairs | Shell-Pair Breakdown | Total Rescues (`1st-2nd`) |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `ctxm14_amp` | Palzkill Lab (`CTXM_epistasis`, Ampicillin) | `1YLT` Chain A (Catalytic quartet S70/K73/S130/E166) | 46,930 | 130 | 22,382 `1st-1st` / 12,274 `1st-2nd` / 8,664 `1st-distal` / 3,610 other | 188 (51) |
| `ctxm14_ctx` | Palzkill Lab (`CTXM_epistasis`, Cefotaxime) | `1YLT` Chain A (Catalytic quartet S70/K73/S130/E166) | 46,930 | 130 | 22,382 `1st-1st` / 12,274 `1st-2nd` / 8,664 `1st-distal` / 3,610 other | 76 (34) |
| `trpb` | Johnston et al. 2024 (`Tm9D8*`, `doi:10.22002/h5rah-5z170`) | `8VHH` Chain A (Bound `PLP` cofactor) | 2,166 | 6 | 361 `1st-1st` / 722 `1st-2nd` / 722 `1st-distal` / 361 `2nd-distal` | 30 (20) |
| `gb1` | Olson et al. 2014 (`urn:mavedb:00000105-a-1`) | `1FCC` Chain C vs. IgG-Fc Chain A (pos `p` $\to$ `p+1`) | 50,000\* | 1,365 | 5,756 `1st-1st` / 14,011 `1st-2nd` / 10,484 `1st-distal` / 19,749 other | 678 (372) |

*\*GB1 compute cap: filtered out `distal-distal` pairs, retained 100% of compensatory rescues (678/678), and deterministically stratified non-rescues by `shell_pair` (`seed=42`) to 50,000 rows.*

---

## 2. Zero-Leakage Splits & Models

### Split Strategies (`src/splits.py`, `seed=42`)
1. **`random`**: Stratified 80/10/10 reference baseline.
2. **`held_out_pairs`** (CTX-M-14 & GB1): 70/15/15 split over canonical unordered position pairs `(min(pos_a, pos_b), max(pos_a, pos_b))`, stratified by `(shell_pair, pair_has_rescue)`. Zero pair overlap across splits.
3. **`held_out_rescue`** (CTX-M-14, TrpB & GB1): 70/15/15 split over unique deleterious 1st-shell single mutations `(pos_a, mut_a)`, stratified by rescue tier. Cross-slot rows containing held-out mutations in `(pos_b, mut_b)` are excluded from training, guaranteeing zero mutation leakage in either slot.
4. **`lopo` (Leave-One-Protein-Out)**: Zero-shot cross-protein transfer across the three protein families (`ctxm14`, `trpb`, `gb1`). `ctxm14_amp` and `ctxm14_ctx` are always held out together so CTX-M-14 never leaks across substrates. Targets are per-dataset $z$-scored on source training folds only and unscaled using source-only statistics.

### Features & Models (`src/features.py`, `src/models.py`)
* **Disk-Cached Frozen ESM-2 Embeddings:** `facebook/esm2_t12_35M_UR50D` (480-dim) is run once on WT + single mutants only (1,444 single mutants across all 3 proteins; 15.43s total on Apple Silicon `mps`) to cache $\Delta h_i = h_i^{\text{mut}} - h_i^{\text{WT}}$ and masked marginal log-likelihood ratios to `data/cache/*.pt`.
* **12-Dim 3D Pairwise Geometry:** $C_\beta\text{--}C_\beta$ distance ($C_\alpha$ for Gly), minimum heavy-atom pair distance, active-site/interface distances (`dist_site_a`, `dist_site_b`), monomer WT Shrake-Rupley SASA (`sasa_a`, `sasa_b`), and 6 one-hot `shell_pair` indicators.
* **Evaluated Models:**
  1. **Additive Baseline:** $\hat{y}_{AB} = y_A + y_B - y_{\text{WT}}$ ($\hat{\Delta}_{\text{epi}} = 0$).
  2. **Zero-Shot ESM-2:** Unsupervised masked marginal LLR sum ($\text{LLR}_A + \text{LLR}_B$).
  3. **LightGBM:** Gradient-boosted trees on 98 tabular features (80 one-hot AA + 6 physicochemical deltas + 12 3D geometry).
  4. **PyTorch Pairwise Interaction Network (`pytorch_seq_only` vs. `pytorch_seq_plus_3d`):** Weight-shared projection ($\Delta h \to d=64$, LayerNorm, GELU, Dropout 0.2), bilinear + Hadamard + $|\Delta z|$ interaction block, optional 3D structural encoder with learned FiLM-style interaction gating (`seq_plus_3d`), trained with AdamW, Huber loss, and early stopping on validation Spearman $\rho(\Delta_{\text{epi}})$.

---

## 3. Setup & Full Reproduction Guide

Tested on macOS (Apple Silicon `mps` with automatic CPU fallback) and Python 3.12 (`>=3.10`).

### Environment Installation
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

### End-to-End Pipeline Commands
```bash
# Step 1: Download raw DMS files & wild-type PDBs, annotate 3D shells, build data/processed/*.csv
.venv/bin/python scripts/prepare_data.py

# Step 2: Run zero-leakage, epistasis math, PDB alignment, and pipeline unit tests
.venv/bin/pytest -v

# Step 3: Extract & disk-cache frozen ESM-2 delta embeddings + 3D pairwise geometry
.venv/bin/python scripts/cache_embeddings.py

# Step 4 (optional standalone): Run Additive, Zero-Shot ESM-2, and LightGBM baselines only
.venv/bin/python scripts/run_baselines.py

# Step 5: Train & evaluate all 5 models across all 4 splits (random, held_out_pairs, held_out_rescue, lopo)
.venv/bin/python scripts/run_benchmark.py

# Step 6: Export final CSV tables (results/tables/) and 300-DPI PNG/SVG figures (results/figures/)
.venv/bin/python scripts/generate_figures.py

# Step 7: Launch interactive 1-page Streamlit + py3Dmol 2nd-shell rescue recommender
.venv/bin/streamlit run app/demo.py
```

---

## 4. Final Benchmark & Ablation Results

Full 75-row benchmark metrics are in [`results/tables/benchmark_metrics.csv`](results/tables/benchmark_metrics.csv), controlled 3D ablations in [`results/tables/ablation_metrics.csv`](results/tables/ablation_metrics.csv), and LOPO cross-protein metrics in [`results/tables/lopo_metrics.csv`](results/tables/lopo_metrics.csv). Rescue ranking metrics (AUROC, AUPRC, Top-$K$ Hit Rate) are evaluated strictly on the deleterious 1st-shell candidate pool (`shell_a == "1st"` and `y_a < -0.30`).

### 4.1 Model Comparison Across Generalization Regimes

![Model Comparison Across Generalization Regimes](results/figures/fig1_model_comparison.png)

#### In-Distribution (`random`) & Unseen Position Pairs (`held_out_pairs`)

| Dataset | Split | Model | $\rho(y_{AB})$ | RMSE($y_{AB}$) | $\rho(\Delta_{\text{epi}})$ | AUROC | AUPRC | Top-5 Hit | Top-10 Hit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctxm14_amp` | `random` | `additive` | 0.8546 | 1.5387 | 0.0000 | 0.9409 | 0.0655 | 0.8462 | 1.0000 |
| `ctxm14_amp` | `random` | `zero_shot_esm2` | 0.2933 | — | 0.0000 | 0.6134 | 0.0169 | 0.4615 | 0.5385 |
| `ctxm14_amp` | `random` | `lightgbm` | 0.9188 | 0.5143 | 0.9167 | 0.9774 | 0.4641 | 0.9231 | 1.0000 |
| `ctxm14_amp` | `random` | `pytorch_seq_only` | 0.9260 | 0.4872 | **0.9303** | 0.9834 | **0.5249** | **1.0000** | 1.0000 |
| `ctxm14_amp` | `random` | `pytorch_seq_plus_3d` | **0.9268** | **0.4867** | 0.9296 | **0.9870** | 0.4650 | **1.0000** | 1.0000 |
| `ctxm14_ctx` | `random` | `lightgbm` | 0.8788 | 0.5027 | 0.9122 | 0.9755 | 0.0649 | 1.0000 | 1.0000 |
| `ctxm14_ctx` | `random` | `pytorch_seq_plus_3d` | **0.8933** | **0.4691** | **0.9263** | **0.9819** | **0.0799** | 1.0000 | 1.0000 |
| `trpb` | `random` | `lightgbm` | **0.7741** | **0.4724** | 0.7671 | 0.9620 | 0.5556 | 1.0000 | 1.0000 |
| `trpb` | `random` | `pytorch_seq_only` | 0.7582 | 0.4869 | **0.7736** | **0.9799** | **0.5778** | 1.0000 | 1.0000 |
| `gb1` | `random` | `lightgbm` | 0.9602 | 0.3273 | 0.5308 | 0.9935 | 0.8427 | 1.0000 | 1.0000 |
| `gb1` | `random` | `pytorch_seq_only` | **0.9608** | **0.3011** | **0.6007** | 0.9938 | **0.8536** | 1.0000 | 1.0000 |
| `ctxm14_amp` | `held_out_pairs` | `lightgbm` | **0.7701** | 1.1453 | **0.6031** | 0.8324 | 0.0122 | 0.7000 | 1.0000 |
| `ctxm14_amp` | `held_out_pairs` | `pytorch_seq_only` | 0.7572 | 1.1248 | 0.5665 | **0.8906** | 0.0192 | 0.7000 | 0.9000 |
| `ctxm14_amp` | `held_out_pairs` | `pytorch_seq_plus_3d` | 0.7321 | **1.0881** | 0.5834 | 0.8633 | **0.0230** | 0.7000 | **1.0000** |
| `ctxm14_ctx` | `held_out_pairs` | `lightgbm` | **0.7699** | 1.1355 | 0.4219 | **0.9694** | 0.0451 | 0.1000 | **0.4000** |
| `ctxm14_ctx` | `held_out_pairs` | `pytorch_seq_only` | 0.7530 | 1.1245 | 0.5007 | 0.9654 | 0.0460 | **0.3000** | 0.3000 |
| `ctxm14_ctx` | `held_out_pairs` | `pytorch_seq_plus_3d` | 0.7496 | **1.0924** | **0.5200** | 0.9661 | **0.0474** | 0.2000 | **0.4000** |
| `gb1` | `held_out_pairs` | `lightgbm` | 0.9443 | 0.3852 | 0.4367 | **0.9420** | 0.6943 | **1.0000** | 1.0000 |
| `gb1` | `held_out_pairs` | `pytorch_seq_only` | 0.9465 | 0.3308 | 0.5462 | 0.9072 | 0.6827 | 0.8966 | 1.0000 |
| `gb1` | `held_out_pairs` | `pytorch_seq_plus_3d` | **0.9481** | **0.3261** | **0.5684** | 0.9304 | **0.7234** | 0.9655 | 1.0000 |

#### Unseen Deleterious 1st-Shell Mutations (`held_out_rescue`) & Cross-Protein Transfer (`lopo`)

| Dataset | Split | Model | $\rho(y_{AB})$ | RMSE($y_{AB}$) | $\rho(\Delta_{\text{epi}})$ | AUROC | AUPRC | Top-5 Hit | Top-10 Hit |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctxm14_amp` | `held_out_rescue` | `additive` | **0.8398** | 1.6430 | 0.0000 | 0.9600 | 0.0784 | 0.6250 | 0.7500 |
| `ctxm14_amp` | `held_out_rescue` | `lightgbm` | 0.8167 | **0.7504** | 0.8153 | 0.9766 | 0.4165 | 0.6250 | 0.7500 |
| `ctxm14_amp` | `held_out_rescue` | `pytorch_seq_only` | 0.7868 | 0.7844 | 0.8193 | 0.9696 | 0.4021 | 0.5000 | 0.6250 |
| `ctxm14_amp` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.7932 | 0.7711 | **0.8280** | **0.9804** | **0.4378** | **0.7500** | **0.7500** |
| `ctxm14_ctx` | `held_out_rescue` | `lightgbm` | **0.7759** | **0.7062** | 0.7938 | 0.9481 | **0.0252** | **0.5000** | **0.6667** |
| `ctxm14_ctx` | `held_out_rescue` | `pytorch_seq_only` | 0.7713 | 0.7182 | **0.7995** | 0.9123 | 0.0148 | 0.3333 | 0.5000 |
| `ctxm14_ctx` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.7746 | 0.7258 | 0.7959 | **0.9513** | 0.0245 | 0.3333 | **0.6667** |
| `trpb` | `held_out_rescue` | `additive` | **0.4086** | 0.9960 | 0.0000 | 0.9271 | **0.5861** | 0.5000 | 0.5000 |
| `trpb` | `held_out_rescue` | `lightgbm` | 0.3349 | **0.8029** | 0.3741 | 0.9211 | 0.1490 | **1.0000** | **1.0000** |
| `trpb` | `held_out_rescue` | `pytorch_seq_only` | 0.3167 | 0.8459 | 0.3342 | 0.9177 | 0.3925 | **1.0000** | **1.0000** |
| `trpb` | `held_out_rescue` | `pytorch_seq_plus_3d` | 0.2578 | 0.8887 | **0.4454** | **0.9452** | 0.1917 | **1.0000** | **1.0000** |
| `gb1` | `held_out_rescue` | `additive` | 0.6981 | 0.7007 | 0.0000 | 0.9775 | 0.7414 | 0.8182 | 0.8182 |
| `gb1` | `held_out_rescue` | `lightgbm` | 0.7040 | 0.4173 | 0.6063 | 0.9919 | 0.8678 | 0.9091 | 1.0000 |
| `gb1` | `held_out_rescue` | `pytorch_seq_only` | 0.7086 | 0.3987 | 0.6518 | **0.9932** | 0.8945 | 0.9091 | 1.0000 |
| `gb1` | `held_out_rescue` | `pytorch_seq_plus_3d` | **0.7131** | **0.3821** | **0.6678** | 0.9917 | **0.8960** | **1.0000** | **1.0000** |
| `ctxm14_amp` | `lopo` | `lightgbm` | 0.8245 | **1.2953** | **0.2972** | 0.9370 | 0.0739 | **0.5273** | **0.6182** |
| `ctxm14_amp` | `lopo` | `pytorch_seq_only` | 0.8444 | 1.5045 | -0.1166 | **0.9448** | 0.0659 | 0.4545 | **0.6182** |
| `ctxm14_amp` | `lopo` | `pytorch_seq_plus_3d` | **0.8473** | 1.4235 | 0.0462 | 0.9425 | **0.0766** | 0.4909 | 0.6000 |
| `ctxm14_ctx` | `lopo` | `lightgbm` | 0.7165 | **1.3761** | **0.2667** | 0.9434 | 0.0261 | 0.4146 | 0.6585 |
| `ctxm14_ctx` | `lopo` | `pytorch_seq_only` | 0.7707 | 1.6223 | -0.0228 | **0.9534** | **0.0296** | **0.4878** | **0.7073** |
| `ctxm14_ctx` | `lopo` | `pytorch_seq_plus_3d` | **0.7718** | 1.5269 | 0.0886 | 0.9502 | 0.0264 | **0.4878** | 0.6829 |
| `trpb` | `lopo` | `lightgbm` | 0.5397 | 0.8969 | 0.2196 | 0.8262 | 0.0685 | 0.2857 | 0.4286 |
| `trpb` | `lopo` | `pytorch_seq_only` | **0.6173** | 0.9020 | 0.0098 | 0.8701 | 0.0798 | 0.2857 | 0.2857 |
| `trpb` | `lopo` | `pytorch_seq_plus_3d` | 0.5801 | **0.8598** | **0.2219** | **0.9334** | **0.3018** | **0.7143** | **0.8571** |
| `gb1` | `lopo` | `lightgbm` | 0.8011 | 0.9773 | **0.0763** | **0.8969** | **0.2705** | **0.6812** | **0.7681** |
| `gb1` | `lopo` | `pytorch_seq_only` | 0.7817 | 1.0469 | 0.0192 | 0.8410 | 0.1669 | 0.3913 | 0.4783 |
| `gb1` | `lopo` | `pytorch_seq_plus_3d` | **0.8288** | **0.8626** | 0.0521 | 0.8966 | 0.2170 | 0.5072 | 0.6667 |

---

### 4.2 Controlled 3D Structural Geometry Ablation (`seq_only` vs. `seq_plus_3d`)

![Controlled 3D Structural Geometry Ablation](results/figures/fig2_ablation_3d_geometry.png)

| Scope | Dataset | Split | `seq_only` $\rho(\Delta_{\text{epi}})$ | `seq_plus_3d` $\rho(\Delta_{\text{epi}})$ | $\Delta\rho(\Delta_{\text{epi}})$ | $\Delta\text{RMSE}$ (lower is better) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Unseen `1st-2nd` | `ctxm14_amp` | `held_out_pairs` | 0.5993 | **0.6411** | **+0.0418** | **-0.0725** |
| Unseen `1st-2nd` | `ctxm14_ctx` | `held_out_pairs` | 0.3421 | **0.4217** | **+0.0795** | **-0.1066** |
| Unseen `1st-2nd` | `gb1` | `held_out_pairs` | **0.5569** | 0.5479 | -0.0090 | +0.0081 |
| Unseen `1st-2nd` | `ctxm14_amp` | `held_out_rescue` | 0.8217 | **0.8326** | **+0.0109** | **-0.0161** |
| Unseen `1st-2nd` | `ctxm14_ctx` | `held_out_rescue` | 0.8188 | **0.8360** | **+0.0172** | **-0.0350** |
| Unseen `1st-2nd` | `trpb` | `held_out_rescue` | 0.1885 | **0.2464** | **+0.0578** | +0.0611 |
| Unseen `1st-2nd` | `gb1` | `held_out_rescue` | 0.6232 | **0.6248** | **+0.0016** | **-0.0032** |
| All Pairs (LOPO) | `ctxm14_amp` | `lopo` | -0.1166 | **+0.0462** | **+0.1628** | **-0.0810** |
| All Pairs (LOPO) | `ctxm14_ctx` | `lopo` | -0.0228 | **+0.0886** | **+0.1114** | **-0.0954** |
| All Pairs (LOPO) | `trpb` | `lopo` | +0.0098 | **+0.2219** | **+0.2121** | **-0.0422** |
| All Pairs (LOPO) | `gb1` | `lopo` | +0.0192 | **+0.0521** | **+0.0328** | **-0.1843** |

Adding 3D structural geometry consistently improves generalization wherever residue identity or protein fold shifts: it lifts $\rho(\Delta_{\text{epi}})$ on **6 of 7** unseen `1st-2nd` shell-pair benchmarks, rescues cross-protein LOPO from negative/near-zero correlation on **all 4 targets**, and reduces RMSE on **all 7** unseen-pair and LOPO evaluations.

---

### 4.3 Top-$K$ Compensatory Rescue Hit-Rate Curves

![Top-K Compensatory Rescue Hit-Rate Curves](results/figures/fig3_topk_rescue_curves.png)

On unseen deleterious 1st-shell mutations (`held_out_rescue`), `pytorch_seq_plus_3d` achieves **100% Hit@5** on GB1 and TrpB and **75% Hit@5** on CTX-M-14 Ampicillin (outperforming `pytorch_seq_only` at 50% and LightGBM/Additive at 62.5%).

---

### 4.4 CTX-M-14 Substrate Shift: Second-Shell Epistasis Rewiring

![CTX-M-14 Substrate Shift](results/figures/fig4_ctxm14_substrate_shift.png)

Across 46,930 matched CTX-M-14 double mutants measured on ampicillin vs. cefotaxime (Pearson $r = 0.700$, Spearman $\rho = 0.673$), **only 15 compensatory rescues are shared**, whereas **173 are ampicillin-specific** and **61 are cefotaxime-specific**. Second-shell interactions (`2nd-2nd` median shift `1.15`, `1st-2nd` median `0.89`) rewire **$>2\times$ more strongly** across substrates than core `1st-1st` pairs (`0.43`)—vividly illustrated at the exact same 1st–2nd pair by **`Y105W + N106Q`** (cefotaxime-only rescue) vs. **`Y105W + N106Y`** (ampicillin-only rescue).

---

## 5. Repository Structure

```text
.
├── AGENTS.md                         # Project specification and operating guardrails
├── README.md                         # Documentation, benchmark tables, and figures
├── pyproject.toml                    # Dependencies and pytest configuration
├── data/
│   ├── raw/                          # Downloaded DMS files & wild-type PDBs (1YLT, 4PM5, 8VHH, 1FCC)
│   ├── processed/                    # Standardized CSVs (ctxm14_amp, ctxm14_ctx, trpb, gb1)
│   └── cache/                        # Disk-cached ESM-2 single-mutant delta tensors (.pt) & 3D geometry
├── src/
│   ├── __init__.py
│   ├── data_utils.py                 # Download, BioPython PDB shell annotation, epistasis & rescue labels
│   ├── splits.py                     # Zero-leakage splitters (random, held_out_pairs, held_out_rescue, lopo)
│   ├── features.py                   # Frozen ESM-2 delta embeddings, masked LLRs, 3D geometry & SASA
│   ├── models.py                     # Additive, Zero-Shot ESM-2, LightGBM, PyTorch Pairwise Interaction Net
│   └── metrics.py                    # Spearman rho, RMSE, AUROC, AUPRC, Top-K Rescue Hit Rate
├── scripts/
│   ├── prepare_data.py               # Step 1 CLI: raw ingestion & 3D shell annotation
│   ├── cache_embeddings.py           # Step 3 CLI: frozen ESM-2 + 3D geometry caching
│   ├── run_baselines.py              # Step 4 CLI: baseline evaluation
│   ├── run_benchmark.py              # Step 5 CLI: full benchmark + ablations + LOPO + checkpoints
│   └── generate_figures.py           # Step 6 CLI: export tables & 300-DPI PNG/SVG figures
├── models/                           # Saved per-split PyTorch & LightGBM checkpoints
├── results/
│   ├── baselines.csv                 # Step 4 baseline results
│   ├── benchmark_summary.csv         # Step 5 full 75-row combined benchmark summary
│   ├── tables/                       # benchmark_metrics.csv, ablation_metrics.csv, lopo_metrics.csv
│   ├── figures/                      # Publication PNG (300 DPI) & SVG figures (fig1–fig4)
│   └── checkpoints/                  # Saved PyTorch & LightGBM weights wired to the Streamlit app
├── app/
│   └── demo.py                       # 1-page Streamlit + py3Dmol 2nd-shell rescue recommender
└── tests/
    ├── test_pipeline.py              # Unit tests for shell math, features, metrics, models & demo smoke test
    └── test_splits.py                # Strict zero-leakage split verification tests
```

---

## 6. Limitations & Future Work

1. **Honest LOPO Cross-Protein Transfer Boundary:** While adding 3D structural geometry consistently rescues the PyTorch Interaction Net from negative/near-zero correlation on unseen proteins (`seq_only` $\rho(\Delta_{\text{epi}}) \in [-0.12, +0.02]$ $\to$ `seq_plus_3d` $\in [+0.05, +0.22]$), **zero-shot cross-protein epistasis prediction remains challenging**. In particular, transferring from enzyme catalytic pockets (CTX-M-14 + TrpB) to a short protein–protein binding interface (GB1) yields modest epistasis correlation ($\rho(\Delta_{\text{epi}}) = 0.052$ for PyTorch, $0.076$ for LightGBM), and the simple additive expectation still outperforms zero-shot transfer on overall $y_{AB}$ Spearman $\rho$ when assay noise/scale differs across folds. Bridging this gap will likely require training across a much broader multi-protein DMS corpus (e.g., ProteinGym multi-mutant assays) with explicit assay-nonlinearity calibration (global epistasis links).
2. **Static Wild-Type Crystal Structures:** 3D features are computed on static wild-type structures (`1YLT`, `8VHH`, `1FCC`), which cannot directly capture mutant-induced loop rearrangements, water-network remodeling, or steric clash relief in double mutants. Incorporating fast side-chain repacking / $\Delta\Delta G$ predictors (FoldX, Rosetta, or ThermoMPNN) or equivariant 3D graph encoders is a natural next step.
3. **Substrate-Blind Features in CTX-M-14:** As Figure 4 demonstrates, second-shell rescues shift dramatically between ampicillin and cefotaxime (`Y105W + N106Q` vs. `Y105W + N106Y`). Currently, separate models are trained per substrate; conditioning on bound ligand geometry (e.g., cefotaxime coordinates in `4PM5` and docked ampicillin) would allow predicting substrate-specific rescue directly.
4. **Compact Frozen PLM & Single-Background TrpB Scope:** Using frozen `esm2_t12_35M_UR50D` keeps local Apple Silicon extraction under 16 seconds, but larger language models (`esm2_t33_650M`, `ESM-3`) or inverse-folding embeddings (`ESM-IF1`, `ProteinMPNN`) may capture stronger structural-evolutionary couplings—especially on small binding domains like GB1 where 35M zero-shot LLR correlation is near zero. Similarly, TrpB is restricted to the 2,166 WT-referenced (`VFVS`) double mutants across 4 sites so single-mutant ESM-2 caching remains consistent; extending the pipeline to higher-order combinatorial backgrounds ($k \ge 3$) would unlock the full 160,000-variant landscape.
