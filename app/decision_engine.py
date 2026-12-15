"""Two-action fraud policy. Amounts are USD, probabilities are on [0, 1]."""

import numpy as np

from fraud_detection.config import load_config


def dynamic_threshold(amount, cost_matrix=None):
    """Break-even probability for one transaction or a batch of transactions."""
    cm = load_config()["cost_matrix"] if cost_matrix is None else cost_matrix
    if cm["true_negative"] != 0 or cm["true_positive"] != 0:
        raise ValueError("The two-action formula assumes zero cost for correct decisions")
    base = cm["false_positive_base"]
    margin = cm["false_positive_amount_rate"]
    rate = cm["false_negative_amount_rate"]
    params = np.asarray([base, margin, rate], dtype=float)
    if not np.isfinite(params).all() or (params < 0).any():
        raise ValueError("Costs must be finite and non-negative")
    a = np.asarray(amount, dtype=np.float64)
    if a.ndim > 1 or not a.size or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected finite non-negative transaction amounts")
    with np.errstate(over="ignore"):
        fp = base + margin * a
        fn = rate * a
        total = fp + fn
    if not np.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Expected a finite, positive sum of error costs")
    return fp / total


def decide(probability, amount, cost_matrix=None):
    """Block at or above the threshold. Never broadcast a score across a batch."""
    threshold = dynamic_threshold(amount, cost_matrix)
    p = np.asarray(probability, dtype=np.float64)
    if p.shape != threshold.shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected one probability in [0, 1] per amount")
    action = np.where(p >= threshold, "BLOCK", "APPROVE")
    return action.item() if action.ndim == 0 else action
