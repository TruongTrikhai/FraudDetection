"""Label-conditional policy costs. No random or observed challenge outcomes."""

import numpy as np

from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.config import validate_step_up


def simulation_loss(actions, approve_loss, block_loss, step_up):
    """Integrate out verification outcomes, conditional on each observed fraud label."""
    validate_step_up(step_up)
    if actions.shape != approve_loss.shape or actions.shape != block_loss.shape:
        raise ValueError("Expected one action and two direct losses per transaction")
    approve = actions == "APPROVE"
    block = actions == "BLOCK"
    if not (approve | block | (actions == "STEP_UP")).all():
        raise ValueError("Unknown policy action")
    verify_loss = step_up["c_su"] + (1 - step_up["r"]) * approve_loss + step_up["a"] * block_loss
    return np.where(approve, approve_loss, np.where(block, block_loss, verify_loss))


def compare_losses(timestamps, m3, m4, config):
    stats, _ = paired_block_bootstrap(
        timestamps, m3, m4, seed=config["seed"], **config["bootstrap"]
    )
    return {
        "m3": float(m3.sum()),
        "m4": float(m4.sum()),
        "savings": float((m3 - m4).sum()),
        "low": stats["intervals"]["savings"]["low"],
        "high": stats["intervals"]["savings"]["high"],
        "blocks": stats["blocks"],
    }


def describe_policy(table, actions, approve_loss, block_loss, m3, m4, step_up):
    """Decompose M4 and compute break-even parameters for the same frozen actions."""
    approved = actions == "APPROVE"
    challenged = actions == "STEP_UP"
    blocked = actions == "BLOCK"
    y = table["isFraud"].to_numpy().astype(bool)
    n = int(challenged.sum())
    fraud_exposure = float(approve_loss[challenged].sum())
    legitimate_exposure = float(block_loss[challenged].sum())
    savings = float((m3 - m4).sum())
    fold = table["fold"].to_numpy()
    folds = []
    for i in np.unique(fold):
        mask = fold == i
        folds.append(
            {
                "fold": int(i),
                "rows": int(mask.sum()),
                "step_up": int(challenged[mask].sum()),
                "m3": float(m3[mask].sum()),
                "m4": float(m4[mask].sum()),
                "savings": float((m3[mask] - m4[mask]).sum()),
            }
        )
    return {
        "approve": int(approved.sum()),
        "block": int(blocked.sum()),
        "step_up": n,
        "step_up_frauds": int((challenged & y).sum()),
        "step_up_legitimate": int((challenged & ~y).sum()),
        "cost": {
            "direct_approve": float(approve_loss[approved].sum()),
            "direct_block": float(block_loss[blocked].sum()),
            "fees": n * step_up["c_su"],
            "missed_after_step": (1 - step_up["r"]) * fraud_exposure,
            "abandonment": step_up["a"] * legitimate_exposure,
        },
        "break_even_r": step_up["r"] - savings / fraud_exposure if fraud_exposure else None,
        "break_even_a": step_up["a"] + savings / legitimate_exposure
        if legitimate_exposure
        else None,
        "break_even_fee": step_up["c_su"] + savings / n if n else None,
        "folds": folds,
    }
