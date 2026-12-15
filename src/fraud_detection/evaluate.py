"""Binary classification metrics and transaction-level decision costs."""

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
)


def _binary(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or not np.isin(arr, [0, 1]).all():
        raise ValueError(f"{name} must be a non-empty binary vector")
    return arr.astype(bool, copy=False)


def _scores(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    labels = _binary(y_true, "y_true")
    if not labels.any() or labels.all():
        raise ValueError("Ranking metrics require both classes")
    scores = np.asarray(y_score, dtype=np.float64)
    if scores.shape != labels.shape or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Expected one probability in [0, 1] per label")
    return labels, scores


def action_costs(y_true, amounts, cost_matrix: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the cost of approving and blocking each transaction, respectively."""
    y = _binary(y_true, "y_true")
    a = np.asarray(amounts, dtype=np.float64)
    if a.shape != y.shape:
        raise ValueError("Lengths of labels and amounts must match")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Transaction amounts must be finite and non-negative")
    cm = cost_matrix
    approve = np.where(y, cm["false_negative_amount_rate"] * a, cm["true_negative"])
    block = np.where(
        y, cm["true_positive"], cm["false_positive_base"] + cm["false_positive_amount_rate"] * a
    )
    return approve, block


def cost_breakdown(y_true, blocked, amounts, cost_matrix: dict) -> dict:
    """Use positive=fraud, blocked=True. Accumulate in float64 without per-row rounding."""
    y = _binary(y_true, "y_true")
    block = _binary(blocked, "blocked")
    if block.shape != y.shape:
        raise ValueError("Lengths of labels and decisions must match")
    approve_cost, block_cost = action_costs(y, amounts, cost_matrix)
    parts = {
        "fp": float(block_cost[~y & block].sum()),
        "fn": float(approve_cost[y & ~block].sum()),
        "tp": float(block_cost[y & block].sum()),
        "tn": float(approve_cost[~y & ~block].sum()),
    }
    return {**parts, "total": sum(parts.values())}


def total_cost(y_true, blocked, amounts, cost_matrix: dict) -> float:
    return cost_breakdown(y_true, blocked, amounts, cost_matrix)["total"]


def recall_at_fpr(y_true, y_score, max_fpr: float) -> tuple[float, float]:
    """Return (best attainable recall, actual FPR) under a cap. Never split tied scores."""
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be in [0, 1]")
    y, score = _scores(y_true, y_score)
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    stop = np.searchsorted(fpr, max_fpr, side="right")
    # Prefer the lowest FPR when several operating points have the same recall.
    i = np.argmax(tpr[:stop])
    return float(tpr[i]), float(fpr[i])


def ranking_metrics(y_true, y_score, *, max_fpr: float) -> dict:
    """Score diagnostics only. The ROC operating point never controls an action."""
    y, score = _scores(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y, score)
    capped_recall, achieved_fpr = recall_at_fpr(y, score, max_fpr)
    return {
        "pr_auc": float(auc(recall, precision)),
        "average_precision": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "max_fpr": max_fpr,
        "recall_at_fpr": capped_recall,
        "achieved_fpr": achieved_fpr,
    }


def evaluate(
    y_true, y_score, amounts, cost_matrix: dict, *, threshold: float, max_fpr: float
) -> dict:
    """Keep the fixed decision threshold separate from the diagnostic ROC operating point."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    y, score = _scores(y_true, y_score)
    block = score >= threshold
    tp = int(np.count_nonzero(y & block))
    fp = int(np.count_nonzero(~y & block))
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return {
        **ranking_metrics(y, score, max_fpr=max_fpr),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "cost": cost_breakdown(y, block, amounts, cost_matrix),
    }
