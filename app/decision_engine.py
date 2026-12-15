"""Fraud decisions with or without additional verification. Amounts are in USD."""

import numpy as np

from fraud_detection.config import load_config, validate_step_up


def _error_costs(amount, cost_matrix):
    cm = load_config()["cost_matrix"] if cost_matrix is None else cost_matrix
    if cm["true_negative"] != 0 or cm["true_positive"] != 0:
        raise ValueError("The policy assumes zero cost for correct decisions")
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
    return fp, fn


def dynamic_threshold(amount, cost_matrix=None):
    """Break-even probability for one transaction or a batch of transactions."""
    fp, fn = _error_costs(amount, cost_matrix)
    return fp / (fp + fn)


def _probability(probability, shape):
    p = np.asarray(probability, dtype=np.float64)
    if p.shape != shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected one probability in [0, 1] per amount")
    return p


def decide(probability, amount, cost_matrix=None):
    """M3 blocks at or above the dynamic threshold."""
    threshold = dynamic_threshold(amount, cost_matrix)
    p = _probability(probability, threshold.shape)
    action = np.where(p >= threshold, "BLOCK", "APPROVE")
    return action.item() if action.ndim == 0 else action


def expected_costs(probability, amount, cost_matrix=None, step_up=None):
    """Expected losses before the label or verification outcome is known."""
    if cost_matrix is None or step_up is None:
        config = load_config()
        if cost_matrix is None:
            cost_matrix = config["cost_matrix"]
        if step_up is None:
            step_up = config.get("step_up")
    validate_step_up(step_up)
    fp, fn = _error_costs(amount, cost_matrix)
    p = _probability(probability, fp.shape)
    approve = p * fn
    block = (1 - p) * fp
    with np.errstate(over="ignore"):
        verify = step_up["c_su"] + (1 - step_up["r"]) * approve + step_up["a"] * block
    if not np.isfinite(verify).all():
        raise ValueError("Non-finite STEP_UP cost")
    return {"APPROVE": approve, "STEP_UP": verify, "BLOCK": block}


def decide_three(probability, amount, cost_matrix=None, step_up=None):
    """M4 requires a strict improvement to request additional verification."""
    costs = expected_costs(probability, amount, cost_matrix, step_up)
    best_direct = np.minimum(costs["APPROVE"], costs["BLOCK"])
    direct = decide(probability, amount, cost_matrix)
    action = np.where(costs["STEP_UP"] < best_direct, "STEP_UP", direct)
    return action.item() if action.ndim == 0 else action
