"""Predictive models for first-to-second shell epistasis and compensatory rescue.

Step 4 implements the three required baselines:
  1. AdditiveBaseline     : y_ab_hat = y_a + y_b - y_wt, delta_epi_hat = 0.
  2. ZeroShotESM2Baseline : Cached ESM-2 masked marginal LLR sum (no supervised fit).
  3. LightGBMEpistasisModel: Gradient-boosted trees on one-hot AA + physicochemical
                             deltas + 3D structural geometry features (98 features).

Step 5 will extend this module with the PyTorch Pairwise Interaction Network
(seq_only and seq_plus_3d).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data_utils import RANDOM_SEED
from src.features import (
    FeatureBundle,
    compute_single_mutant_context,
    select_device,
    set_all_seeds,
)
from src.metrics import safe_spearman


def additive_expectation(df: pd.DataFrame) -> np.ndarray:
    """Compute additive expectation y_A + y_B - y_WT."""
    return (
        df["y_a"].to_numpy(dtype=np.float64)
        + df["y_b"].to_numpy(dtype=np.float64)
        - df["y_wt"].to_numpy(dtype=np.float64)
    )


@dataclass
class ModelPredictions:
    """Standardized prediction output across all benchmark models."""

    y_ab_pred: np.ndarray
    delta_epi_pred: np.ndarray
    rescue_scores: np.ndarray
    calibrated_y_ab: bool = True


class AdditiveBaseline:
    """Non-epistatic additive baseline: y_ab_hat = y_a + y_b - y_wt (delta_epi_hat = 0)."""

    name: str = "additive"

    def fit(self, *args, **kwargs) -> "AdditiveBaseline":
        return self

    def predict(self, df: pd.DataFrame, bundle: Optional[FeatureBundle] = None) -> ModelPredictions:
        y_add = additive_expectation(df)
        depi = np.zeros_like(y_add, dtype=np.float64)
        return ModelPredictions(
            y_ab_pred=y_add,
            delta_epi_pred=depi,
            rescue_scores=y_add,
            calibrated_y_ab=True,
        )


class ZeroShotESM2Baseline:
    """Unsupervised ESM-2 masked marginal log-likelihood ratio sum baseline."""

    name: str = "zero_shot_esm2"

    def fit(self, *args, **kwargs) -> "ZeroShotESM2Baseline":
        return self

    def predict(self, df: pd.DataFrame, bundle: FeatureBundle) -> ModelPredictions:
        llr_sum = bundle.zero_shot_llr_sum.astype(np.float64)
        depi = np.zeros_like(llr_sum, dtype=np.float64)
        return ModelPredictions(
            y_ab_pred=llr_sum,
            delta_epi_pred=depi,
            rescue_scores=llr_sum,
            calibrated_y_ab=False,
        )


class LightGBMEpistasisModel:
    """LightGBM tabular baseline predicting pairwise delta_epi from 98 AA + 3D features."""

    name: str = "lightgbm"

    def __init__(
        self,
        seed: int = RANDOM_SEED,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        stopping_rounds: int = 50,
    ) -> None:
        self.seed = seed
        self.stopping_rounds = stopping_rounds
        self.params = dict(
            objective="regression",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbose=-1,
        )
        self.model: Optional[lgb.LGBMRegressor] = None
        # Optional affine unscaling (mean, std) and floor-span monotonic global-epistasis mode
        self.target_unscale_mean: float = 0.0
        self.target_unscale_std: float = 1.0
        self.use_global_epi: bool = False
        self.target_span: float = 1.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        target_unscale: Tuple[float, float] = (0.0, 1.0),
        single_ctx_train: Optional[np.ndarray] = None,
        single_ctx_val: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        target_span: float = 1.0,
    ) -> "LightGBMEpistasisModel":
        self.target_unscale_mean = float(target_unscale[0])
        self.target_unscale_std = float(target_unscale[1])
        self.use_global_epi = single_ctx_train is not None
        self.target_span = float(target_span)

        params = dict(self.params)
        if self.use_global_epi and single_ctx_train is not None:
            X_tr_use = np.concatenate([X_train, single_ctx_train], axis=1).astype(np.float32)
            X_va_use = (
                np.concatenate([X_val, single_ctx_val], axis=1).astype(np.float32)
                if (X_val is not None and single_ctx_val is not None)
                else None
            )
            params["monotone_constraints"] = [0] * X_train.shape[1] + [1] * single_ctx_train.shape[1]
        else:
            X_tr_use = X_train
            X_va_use = X_val

        self.model = lgb.LGBMRegressor(**params)
        fit_kwargs: Dict[str, object] = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if X_va_use is not None and y_val is not None and len(X_va_use) > 0:
            fit_kwargs["eval_X"] = X_va_use
            fit_kwargs["eval_y"] = y_val
            fit_kwargs["eval_metric"] = "rmse"
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(stopping_rounds=self.stopping_rounds, verbose=False)
            ]

        self.model.fit(X_tr_use, y_train, **fit_kwargs)
        return self

    def predict_delta_epi(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMEpistasisModel must be fitted before calling predict.")
        raw_pred = np.asarray(self.model.predict(X, num_threads=1), dtype=np.float64)
        return raw_pred * self.target_unscale_std + self.target_unscale_mean

    def predict(
        self,
        df: pd.DataFrame,
        bundle: FeatureBundle,
        target_span: Optional[float] = None,
    ) -> ModelPredictions:
        if self.use_global_epi:
            if self.model is None:
                raise RuntimeError("LightGBMEpistasisModel must be fitted before calling predict.")
            span = float(self.target_span if target_span is None else target_span)
            s_ctx = compute_single_mutant_context(df, default_span=span)
            X_use = np.concatenate([bundle.tabular, s_ctx], axis=1).astype(np.float32)
            raw_y_ab_norm = np.asarray(self.model.predict(X_use, num_threads=1), dtype=np.float64)
            y_ab_hat = raw_y_ab_norm * span + df["y_wt"].to_numpy(dtype=np.float64)
            depi_hat = y_ab_hat - additive_expectation(df)
            return ModelPredictions(
                y_ab_pred=y_ab_hat,
                delta_epi_pred=depi_hat,
                rescue_scores=y_ab_hat,
                calibrated_y_ab=True,
            )

        depi_hat = self.predict_delta_epi(bundle.tabular)
        y_ab_hat = additive_expectation(df) + depi_hat
        return ModelPredictions(
            y_ab_pred=y_ab_hat,
            delta_epi_pred=depi_hat,
            rescue_scores=y_ab_hat,
            calibrated_y_ab=True,
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "params": self.params,
                "seed": self.seed,
                "stopping_rounds": self.stopping_rounds,
                "target_unscale_mean": self.target_unscale_mean,
                "target_unscale_std": self.target_unscale_std,
                "use_global_epi": self.use_global_epi,
                "target_span": self.target_span,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "LightGBMEpistasisModel":
        payload = joblib.load(path)
        obj = cls(
            seed=payload["seed"],
            stopping_rounds=payload["stopping_rounds"],
            **{
                k: v
                for k, v in payload["params"].items()
                if k
                in {
                    "n_estimators",
                    "learning_rate",
                    "num_leaves",
                    "min_child_samples",
                    "subsample",
                    "colsample_bytree",
                    "reg_alpha",
                    "reg_lambda",
                }
            },
        )
        obj.model = payload["model"]
        obj.target_unscale_mean = payload["target_unscale_mean"]
        obj.target_unscale_std = payload["target_unscale_std"]
        obj.use_global_epi = bool(payload.get("use_global_epi", False))
        obj.target_span = float(payload.get("target_span", 1.0))
        return obj


# ---------------------------------------------------------------------------
# Primary Model: PyTorch Pairwise Interaction Network (seq_only & seq_plus_3d)
# ---------------------------------------------------------------------------

# Indices of continuous 3D geometry features to z-standardize on train split only
# (indices 6..11 are binary one-hot shell_pair indicators and are left unscaled).
CONTINUOUS_GEOM_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)


class SaturatingMonotonicGlobalEpistasis(nn.Module):
    """Bounded, strictly monotonic global-epistasis curve on floor-normalized single mutants.

    Maps ``[y_a_norm, y_b_norm, y_add_norm, min_norm, max_norm]`` to the global epistasis
    component ``delta_epi_global = g(y_a, y_b) - y_add`` using strictly positive weights
    (via softplus) and sigmoid bases plus a tiny bounded linear tie-breaker (<= 0.15 * y_add).
    Guarantees dy_global/dy_a > 0 and dy_global/dy_b > 0 everywhere while saturating cleanly
    near the assay floor (-1.0) across heterogeneous proteins.
    """

    def __init__(self, in_dim: int = 5, n_basis: int = 16) -> None:
        super().__init__()
        self.raw_w1 = nn.Parameter(torch.empty(n_basis, in_dim))
        self.b1 = nn.Parameter(torch.linspace(-2.0, 2.0, n_basis))
        self.raw_w2 = nn.Parameter(torch.empty(1, n_basis))
        self.out_bias = nn.Parameter(torch.tensor(-1.0))
        self.raw_eps_slope = nn.Parameter(torch.tensor(-2.0))
        nn.init.normal_(self.raw_w1, mean=-0.5, std=0.4)
        nn.init.normal_(self.raw_w2, mean=-1.5, std=0.2)

    def forward(self, single_feats: torch.Tensor) -> torch.Tensor:
        y_add = single_feats[:, 2]
        w1 = F.softplus(self.raw_w1)
        w2 = F.softplus(self.raw_w2)
        h = torch.sigmoid(F.linear(single_feats, w1, self.b1))
        eps_slope = 0.15 * torch.sigmoid(self.raw_eps_slope)
        y_global = F.linear(h, w2).squeeze(-1) + self.out_bias + eps_slope * y_add
        return y_global - y_add


class PairwiseInteractionNet(nn.Module):
    """Pairwise Interaction Network over frozen ESM-2 delta embeddings and 3D geometry.

    Architecture:
      1. Optional SaturatingMonotonicGlobalEpistasis branch (use_global_epi=True) capturing
         universal floor/ceiling global epistasis from floor-normalized single-mutant fitness.
      2. Shared projection: delta_h_a, delta_h_b (480) -> d with LayerNorm + GELU + Dropout.
      3. Bilinear interaction block: Bilinear(d, d, bilinear_dim) + Hadamard (z_a * z_b) + |z_a - z_b|,
         optionally enriched with 9-dim fold-invariant biophysical deltas + complementarity terms.
      4. Optional 3D geometry fusion (use_3d=True): projects 12-dim 3D structural vector to 32-dim,
         applies a learned FiLM-style structural gate to the Hadamard interaction term (and soft
         proximity modulation when use_global_epi=True), and concatenates geometry into the head.
      5. MLP regression head outputting scalar delta_epi_hat.
    """

    def __init__(
        self,
        embed_dim: int = 480,
        geom_dim: int = 12,
        proj_dim: int = 64,
        bilinear_dim: int = 32,
        geom_hidden_dim: int = 32,
        dropout: float = 0.2,
        use_3d: bool = True,
        use_global_epi: bool = False,
        single_dim: int = 5,
        phys_dim: int = 9,
        phys_hidden_dim: int = 24,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.geom_dim = geom_dim
        self.proj_dim = proj_dim
        self.bilinear_dim = bilinear_dim
        self.geom_hidden_dim = geom_hidden_dim
        self.dropout_p = dropout
        self.use_3d = use_3d
        self.use_global_epi = use_global_epi
        self.single_dim = single_dim
        self.phys_dim = phys_dim
        self.phys_hidden_dim = phys_hidden_dim

        if self.use_global_epi:
            self.global_epi = SaturatingMonotonicGlobalEpistasis(in_dim=single_dim, n_basis=16)
            self.phys_encoder = nn.Sequential(
                nn.Linear(phys_dim, phys_hidden_dim),
                nn.LayerNorm(phys_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.spec_scale = nn.Parameter(torch.tensor(0.20))
        else:
            self.global_epi = None
            self.phys_encoder = None
            self.spec_scale = None

        # Shared single-mutation projection block
        self.mut_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Bilinear pairwise interaction block
        self.bilinear = nn.Bilinear(proj_dim, proj_dim, bilinear_dim)
        self.bilinear_norm = nn.LayerNorm(bilinear_dim)

        extra_phys = phys_hidden_dim if self.use_global_epi else 0

        # Optional 3D structural encoder + interaction gate
        if self.use_3d:
            self.geom_encoder = nn.Sequential(
                nn.Linear(geom_dim, geom_hidden_dim),
                nn.LayerNorm(geom_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            )
            self.geom_gate = nn.Sequential(
                nn.Linear(geom_hidden_dim, proj_dim),
                nn.Sigmoid(),
            )
            self.dist_gate = (
                nn.Sequential(nn.Linear(geom_hidden_dim, 1), nn.Sigmoid())
                if self.use_global_epi
                else None
            )
            fused_dim = 4 * proj_dim + bilinear_dim + extra_phys + geom_hidden_dim
        else:
            self.geom_encoder = None
            self.geom_gate = None
            self.dist_gate = None
            fused_dim = 4 * proj_dim + bilinear_dim + extra_phys

        head_hidden = 64 if self.use_global_epi else 128
        head_mid = 32 if self.use_global_epi else 64
        self.head = nn.Sequential(
            nn.Linear(fused_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_mid),
            nn.GELU(),
            nn.Linear(head_mid, 1),
        )

    def forward(
        self,
        delta_h_a: torch.Tensor,
        delta_h_b: torch.Tensor,
        geom: Optional[torch.Tensor] = None,
        single_ctx: Optional[torch.Tensor] = None,
        phys: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_a = self.mut_proj(delta_h_a)
        z_b = self.mut_proj(delta_h_b)

        hadamard = z_a * z_b
        abs_diff = torch.abs(z_a - z_b)
        bilin = self.bilinear_norm(self.bilinear(z_a, z_b))

        parts = [z_a, z_b]
        g_emb: Optional[torch.Tensor] = None
        if self.use_3d:
            if geom is None:
                raise ValueError("geom tensor is required when use_3d=True")
            g_emb = self.geom_encoder(geom)
            gate = self.geom_gate(g_emb)
            hadamard = hadamard * gate

        parts.extend([hadamard, abs_diff, bilin])
        if self.use_global_epi:
            if single_ctx is None or phys is None:
                raise ValueError("single_ctx and phys tensors are required when use_global_epi=True")
            parts.append(self.phys_encoder(phys))
        if self.use_3d and g_emb is not None:
            parts.append(g_emb)

        fused = torch.cat(parts, dim=-1)
        spec_out = self.head(fused).squeeze(-1)

        if self.use_global_epi and self.global_epi is not None and self.spec_scale is not None:
            delta_global = self.global_epi(single_ctx)
            if self.use_3d and self.dist_gate is not None and g_emb is not None:
                spec_out = spec_out * self.dist_gate(g_emb).squeeze(-1)
            return delta_global + self.spec_scale * spec_out

        return spec_out


class PyTorchEpistasisModel:
    """Trainer, evaluator, and checkpoint manager for PairwiseInteractionNet."""

    def __init__(
        self,
        use_3d: bool = True,
        use_global_epi: bool = False,
        embed_dim: int = 480,
        geom_dim: int = 12,
        proj_dim: int = 64,
        bilinear_dim: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        huber_beta: float = 0.5,
        max_epochs: int = 60,
        patience: int = 10,
        batch_size: int = 512,
        seed: int = RANDOM_SEED,
        device: Optional[torch.device] = None,
    ) -> None:
        self.use_3d = use_3d
        self.use_global_epi = use_global_epi
        self.name = "pytorch_seq_plus_3d" if use_3d else "pytorch_seq_only"
        self.embed_dim = embed_dim
        self.geom_dim = geom_dim
        self.proj_dim = proj_dim
        self.bilinear_dim = bilinear_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.huber_beta = huber_beta
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.seed = seed
        self.device = select_device(prefer_mps=True) if device is None else device

        set_all_seeds(seed)
        self.net = PairwiseInteractionNet(
            embed_dim=embed_dim,
            geom_dim=geom_dim,
            proj_dim=proj_dim,
            bilinear_dim=bilinear_dim,
            dropout=dropout,
            use_3d=use_3d,
            use_global_epi=use_global_epi,
        ).to(self.device)

        # Train-only continuous 3D geometry & biophysical standardization stats
        self.geom_mean: np.ndarray = np.zeros(len(CONTINUOUS_GEOM_INDICES), dtype=np.float32)
        self.geom_std: np.ndarray = np.ones(len(CONTINUOUS_GEOM_INDICES), dtype=np.float32)
        self.phys_mean: np.ndarray = np.zeros(9, dtype=np.float32)
        self.phys_std: np.ndarray = np.ones(9, dtype=np.float32)
        # Optional affine unscaling (mean, std) or floor-span scaling
        self.target_unscale_mean: float = 0.0
        self.target_unscale_std: float = 1.0
        self.target_span: float = 1.0
        self.best_val_spearman: float = float("-inf")
        self.best_epoch: int = 0
        self.history: List[Dict[str, float]] = []

    def _fit_geom_scaler(self, geom_train: np.ndarray) -> None:
        cont = geom_train[:, list(CONTINUOUS_GEOM_INDICES)].astype(np.float64)
        mean = cont.mean(axis=0)
        std = cont.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.geom_mean = mean.astype(np.float32)
        self.geom_std = std.astype(np.float32)

    def _transform_geom(self, geom: np.ndarray) -> np.ndarray:
        out = np.array(geom, dtype=np.float32, copy=True)
        idx = list(CONTINUOUS_GEOM_INDICES)
        out[:, idx] = (out[:, idx] - self.geom_mean) / self.geom_std
        return out

    def _fit_phys_scaler(self, phys_train: np.ndarray) -> None:
        arr = phys_train.astype(np.float64)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.phys_mean = mean.astype(np.float32)
        self.phys_std = std.astype(np.float32)

    def _transform_phys(self, phys: np.ndarray) -> np.ndarray:
        return ((np.asarray(phys, dtype=np.float32) - self.phys_mean) / self.phys_std).astype(
            np.float32
        )

    def fit(
        self,
        dh_a_tr: np.ndarray,
        dh_b_tr: np.ndarray,
        geom_tr: np.ndarray,
        y_tr: np.ndarray,
        dh_a_va: np.ndarray,
        dh_b_va: np.ndarray,
        geom_va: np.ndarray,
        y_va: np.ndarray,
        target_unscale: Tuple[float, float] = (0.0, 1.0),
        single_ctx_tr: Optional[np.ndarray] = None,
        single_ctx_va: Optional[np.ndarray] = None,
        phys_tr: Optional[np.ndarray] = None,
        phys_va: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        val_groups: Optional[np.ndarray] = None,
        val_y_ab: Optional[np.ndarray] = None,
        target_span: float = 1.0,
    ) -> "PyTorchEpistasisModel":
        set_all_seeds(self.seed)
        self.target_unscale_mean = float(target_unscale[0])
        self.target_unscale_std = float(target_unscale[1])
        self.target_span = float(target_span)

        self._fit_geom_scaler(geom_tr)
        g_tr_s = self._transform_geom(geom_tr)
        g_va_s = self._transform_geom(geom_va)

        if self.use_global_epi:
            if single_ctx_tr is None or single_ctx_va is None or phys_tr is None or phys_va is None:
                raise ValueError(
                    "single_ctx_{tr,va} and phys_{tr,va} are required when use_global_epi=True"
                )
            self._fit_phys_scaler(phys_tr)
            p_tr_s = self._transform_phys(phys_tr)
            p_va_s = self._transform_phys(phys_va)
            s_tr_arr = np.ascontiguousarray(single_ctx_tr, dtype=np.float32)
            s_va_arr = np.ascontiguousarray(single_ctx_va, dtype=np.float32)
        else:
            p_tr_s = np.zeros((len(y_tr), 1), dtype=np.float32)
            p_va_s = np.zeros((len(y_va), 1), dtype=np.float32)
            s_tr_arr = np.zeros((len(y_tr), 1), dtype=np.float32)
            s_va_arr = np.zeros((len(y_va), 1), dtype=np.float32)

        w_tr_arr = (
            np.ascontiguousarray(sample_weight, dtype=np.float32)
            if sample_weight is not None
            else np.ones(len(y_tr), dtype=np.float32)
        )

        # Use smaller batch size on small landscapes (e.g., TrpB) for stable gradient updates
        eff_bs = min(self.batch_size, max(64, len(y_tr) // 16))
        gen = torch.Generator()
        gen.manual_seed(self.seed)

        train_ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(dh_a_tr, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(dh_b_tr, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(g_tr_s, dtype=np.float32)),
            torch.from_numpy(s_tr_arr),
            torch.from_numpy(np.ascontiguousarray(p_tr_s, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)),
            torch.from_numpy(w_tr_arr),
        )
        train_loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=True, generator=gen)

        optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs, eta_min=self.lr * 0.05
        )
        criterion = nn.SmoothL1Loss(beta=self.huber_beta, reduction="none")

        best_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_val_spearman = float("-inf")
        self.best_epoch = 0
        self.history = []
        epochs_no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            self.net.train()
            train_loss_sum = 0.0
            n_seen = 0
            for ba, bb, bg, bs_ctx, bp, by, bw in train_loader:
                ba = ba.to(self.device)
                bb = bb.to(self.device)
                bg = bg.to(self.device)
                bs_ctx = bs_ctx.to(self.device)
                bp = bp.to(self.device)
                by = by.to(self.device)
                bw = bw.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                preds = self.net(
                    ba,
                    bb,
                    bg if self.use_3d else None,
                    single_ctx=bs_ctx if self.use_global_epi else None,
                    phys=bp if self.use_global_epi else None,
                )
                loss = (criterion(preds, by) * bw).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=2.0)
                optimizer.step()

                bs = len(by)
                train_loss_sum += float(loss.detach().item()) * bs
                n_seen += bs

            scheduler.step()

            # Evaluate on validation set using Spearman rho (per-protein balanced when val_groups given)
            val_raw = self._predict_raw(
                dh_a_va,
                dh_b_va,
                g_va_s,
                single_ctx=s_va_arr if self.use_global_epi else None,
                phys_scaled=p_va_s if self.use_global_epi else None,
            )
            if val_groups is not None:
                va_y_add = s_va_arr[:, 2] if self.use_global_epi else None
                grp_scores = []
                for g in np.unique(val_groups):
                    mask = val_groups == g
                    r_epi = safe_spearman(y_va[mask], val_raw[mask])
                    if val_y_ab is not None and va_y_add is not None:
                        r_y = safe_spearman(val_y_ab[mask], (va_y_add + val_raw)[mask])
                        grp_scores.append(0.5 * r_epi + 0.5 * r_y)
                    else:
                        grp_scores.append(r_epi)
                val_rho = float(np.mean(grp_scores))
            else:
                val_rho = safe_spearman(y_va, val_raw)
            val_loss = float(np.mean((y_va - val_raw) ** 2))
            self.history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss_sum / max(1, n_seen),
                    "val_mse": val_loss,
                    "val_spearman": val_rho,
                }
            )

            if val_rho > self.best_val_spearman + 1e-4:
                self.best_val_spearman = val_rho
                self.best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
            self.net.to(self.device)
        return self

    def _predict_raw(
        self,
        dh_a: np.ndarray,
        dh_b: np.ndarray,
        geom_scaled: np.ndarray,
        single_ctx: Optional[np.ndarray] = None,
        phys_scaled: Optional[np.ndarray] = None,
        batch_size: int = 2048,
    ) -> np.ndarray:
        self.net.eval()
        n = len(dh_a)
        preds = np.empty(n, dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                ba = torch.from_numpy(np.ascontiguousarray(dh_a[start:end], dtype=np.float32)).to(
                    self.device
                )
                bb = torch.from_numpy(np.ascontiguousarray(dh_b[start:end], dtype=np.float32)).to(
                    self.device
                )
                bg = (
                    torch.from_numpy(
                        np.ascontiguousarray(geom_scaled[start:end], dtype=np.float32)
                    ).to(self.device)
                    if self.use_3d
                    else None
                )
                bs_ctx = (
                    torch.from_numpy(
                        np.ascontiguousarray(single_ctx[start:end], dtype=np.float32)
                    ).to(self.device)
                    if (self.use_global_epi and single_ctx is not None)
                    else None
                )
                bp = (
                    torch.from_numpy(
                        np.ascontiguousarray(phys_scaled[start:end], dtype=np.float32)
                    ).to(self.device)
                    if (self.use_global_epi and phys_scaled is not None)
                    else None
                )
                out = self.net(ba, bb, bg, single_ctx=bs_ctx, phys=bp)
                preds[start:end] = out.detach().cpu().numpy().astype(np.float64)
        return preds

    def predict_delta_epi(
        self,
        bundle: FeatureBundle,
        df: Optional[pd.DataFrame] = None,
        target_span: Optional[float] = None,
    ) -> np.ndarray:
        g_s = self._transform_geom(bundle.geom)
        if self.use_global_epi:
            if df is None:
                raise ValueError("df is required for predict_delta_epi when use_global_epi=True")
            span = float(self.target_span if target_span is None else target_span)
            s_ctx = compute_single_mutant_context(df, default_span=span)
            p_s = self._transform_phys(bundle.phys)
            raw_pred = self._predict_raw(
                bundle.delta_h_a,
                bundle.delta_h_b,
                g_s,
                single_ctx=s_ctx,
                phys_scaled=p_s,
            )
            return raw_pred * span
        raw_pred = self._predict_raw(bundle.delta_h_a, bundle.delta_h_b, g_s)
        return raw_pred * self.target_unscale_std + self.target_unscale_mean

    def predict(
        self,
        df: pd.DataFrame,
        bundle: FeatureBundle,
        target_span: Optional[float] = None,
    ) -> ModelPredictions:
        depi_hat = self.predict_delta_epi(bundle, df=df, target_span=target_span)
        y_ab_hat = additive_expectation(df) + depi_hat
        return ModelPredictions(
            y_ab_pred=y_ab_hat,
            delta_epi_pred=depi_hat,
            rescue_scores=y_ab_hat,
            calibrated_y_ab=True,
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "use_3d": self.use_3d,
            "use_global_epi": self.use_global_epi,
            "embed_dim": self.embed_dim,
            "geom_dim": self.geom_dim,
            "proj_dim": self.proj_dim,
            "bilinear_dim": self.bilinear_dim,
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "huber_beta": self.huber_beta,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "geom_mean": self.geom_mean,
            "geom_std": self.geom_std,
            "phys_mean": self.phys_mean,
            "phys_std": self.phys_std,
            "target_unscale_mean": self.target_unscale_mean,
            "target_unscale_std": self.target_unscale_std,
            "target_span": self.target_span,
            "best_val_spearman": self.best_val_spearman,
            "best_epoch": self.best_epoch,
            "state_dict": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        device: Optional[torch.device] = None,
    ) -> "PyTorchEpistasisModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            use_3d=payload["use_3d"],
            use_global_epi=bool(payload.get("use_global_epi", False)),
            embed_dim=payload["embed_dim"],
            geom_dim=payload["geom_dim"],
            proj_dim=payload["proj_dim"],
            bilinear_dim=int(payload.get("bilinear_dim", 32)),
            dropout=payload["dropout"],
            lr=payload["lr"],
            weight_decay=payload["weight_decay"],
            huber_beta=payload["huber_beta"],
            max_epochs=payload["max_epochs"],
            patience=payload["patience"],
            batch_size=payload["batch_size"],
            seed=payload["seed"],
            device=device,
        )
        obj.geom_mean = payload["geom_mean"]
        obj.geom_std = payload["geom_std"]
        if "phys_mean" in payload:
            obj.phys_mean = payload["phys_mean"]
            obj.phys_std = payload["phys_std"]
        obj.target_unscale_mean = payload["target_unscale_mean"]
        obj.target_unscale_std = payload["target_unscale_std"]
        obj.target_span = float(payload.get("target_span", 1.0))
        obj.best_val_spearman = payload["best_val_spearman"]
        obj.best_epoch = payload["best_epoch"]
        obj.net.load_state_dict(payload["state_dict"])
        obj.net.to(obj.device)
        obj.net.eval()
        return obj

