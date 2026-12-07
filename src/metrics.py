"""Evaluation metrics for epistasis regression and compensatory rescue ranking.

Implements all metrics required by AGENTS.md Section 7:
  - Regression: Spearman rank correlation (rho) and RMSE on both y_ab and delta_epi.
  - Rescue ranking (evaluated on the deleterious 1st-shell candidate pool):
      * AUROC and AUPRC
      * Top-K Rescue Hit Rate (Top-5, Top-10, and arbitrary K curves)
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data_utils import TAU_DEL


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rho, returning 0.0 for constant predictions/targets."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) < 2 or np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return 0.0
    rho, _ = spearmanr(y_true, y_pred)
    return 0.0 if not np.isfinite(rho) else float(rho)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def rescue_classification_metrics(
    df: pd.DataFrame,
    rescue_scores: np.ndarray,
    tau_del: float = TAU_DEL,
) -> Dict[str, float]:
    """Compute AUROC and AUPRC over the deleterious 1st-shell candidate pool.

    Restricts evaluation to rows with ``shell_a == '1st'`` and ``y_a < tau_del``
    (matching the task of ranking candidate rescue partners for a deleterious
    1st-shell mutation). Returns NaN if the pool lacks positive or negative examples.
    """
    scores = np.asarray(rescue_scores, dtype=np.float64)
    pool_mask = (df["shell_a"].to_numpy() == "1st") & (df["y_a"].to_numpy(dtype=np.float64) < tau_del)
    if not pool_mask.any():
        return {"auroc": float("nan"), "auprc": float("nan"), "n_rescue_pool": 0, "n_rescues": 0}

    y_bin = df["is_rescue"].to_numpy(dtype=int)[pool_mask]
    s_pool = scores[pool_mask]
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)

    if n_pos == 0 or n_neg == 0:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "n_rescue_pool": int(len(y_bin)),
            "n_rescues": n_pos,
        }

    return {
        "auroc": float(roc_auc_score(y_bin, s_pool)),
        "auprc": float(average_precision_score(y_bin, s_pool)),
        "n_rescue_pool": int(len(y_bin)),
        "n_rescues": n_pos,
    }


def top_k_rescue_hit_rates(
    df: pd.DataFrame,
    rescue_scores: np.ndarray,
    ks: Sequence[int] = (5, 10),
    tau_del: float = TAU_DEL,
    shell_pair_filter: str | None = None,
) -> Dict[int, float]:
    """Compute mean Top-K Rescue Hit Rate across deleterious 1st-shell query mutations.

    For each unique deleterious 1st-shell mutation ``(pos_a, mut_a)`` that has at least
    one true rescue partner in ``df`` (optionally filtered to ``shell_pair_filter``, e.g.,
    ``'1st-2nd'``), ranks all its candidate partners by descending ``rescue_scores``
    (tie-broken deterministically by row order) and records 1 if at least one true rescue
    appears within the top K, else 0.
    """
    scores = np.asarray(rescue_scores, dtype=np.float64)
    mask = (df["shell_a"].to_numpy() == "1st") & (df["y_a"].to_numpy(dtype=np.float64) < tau_del)
    if shell_pair_filter is not None:
        mask = mask & (df["shell_pair"].to_numpy() == shell_pair_filter)

    if not mask.any():
        return {k: float("nan") for k in ks}

    sub = df.loc[mask, ["pos_a", "mut_a", "is_rescue"]].copy()
    sub["_score"] = scores[mask]

    hits_by_k: Dict[int, list[float]] = {k: [] for k in ks}
    for _, grp in sub.groupby(["pos_a", "mut_a"], sort=True):
        if int(grp["is_rescue"].sum()) == 0:
            continue
        # Stable descending sort by score
        ordered = grp.sort_values("_score", ascending=False, kind="mergesort")
        labels = ordered["is_rescue"].to_numpy(dtype=int)
        for k in ks:
            hits_by_k[k].append(1.0 if labels[:k].sum() > 0 else 0.0)

    out: Dict[int, float] = {}
    for k in ks:
        out[k] = float(np.mean(hits_by_k[k])) if hits_by_k[k] else float("nan")
    return out


def evaluate_predictions(
    df: pd.DataFrame,
    y_ab_pred: np.ndarray,
    delta_epi_pred: np.ndarray,
    rescue_scores: np.ndarray | None = None,
    ks: Sequence[int] = (5, 10),
    tau_del: float = TAU_DEL,
    compute_rmse_y_ab: bool = True,
) -> Dict[str, float]:
    """Compute the full benchmark metric dictionary for a model's predictions."""
    y_ab_true = df["y_ab"].to_numpy(dtype=np.float64)
    depi_true = df["delta_epi"].to_numpy(dtype=np.float64)
    y_ab_hat = np.asarray(y_ab_pred, dtype=np.float64)
    depi_hat = np.asarray(delta_epi_pred, dtype=np.float64)
    r_scores = y_ab_hat if rescue_scores is None else np.asarray(rescue_scores, dtype=np.float64)

    cls = rescue_classification_metrics(df, r_scores, tau_del=tau_del)
    hits = top_k_rescue_hit_rates(df, r_scores, ks=ks, tau_del=tau_del)

    metrics: Dict[str, float] = {
        "n_test": int(len(df)),
        "n_rescues": cls["n_rescues"],
        "spearman_y_ab": safe_spearman(y_ab_true, y_ab_hat),
        "rmse_y_ab": rmse(y_ab_true, y_ab_hat) if compute_rmse_y_ab else float("nan"),
        "spearman_delta_epi": safe_spearman(depi_true, depi_hat),
        "rmse_delta_epi": rmse(depi_true, depi_hat),
        "auroc": cls["auroc"],
        "auprc": cls["auprc"],
    }
    for k in ks:
        metrics[f"top{k}_hit_rate"] = hits[k]
    return metrics
