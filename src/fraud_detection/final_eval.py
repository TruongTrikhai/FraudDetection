"""Frozen policy comparisons. No model fitting or threshold search."""

import polars as pl

from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.evaluate import action_costs, ranking_metrics
from fraud_detection.sensitivity import simulation_loss
from fraud_detection.split import KEYS

# Fixed before opening Test. B2/M1 come from GPU v14, M2 from v18/v19.
THRESHOLDS = {
    "B0": 0.5,
    "B1": 0.5,
    "B2": 0.12451023754480062,
    "M0": 0.5,
    "M1": 0.09126031740736161,
    "M2": 0.16270143124744296,
}
SCORES = {
    "B0": "xgboost",
    "B1": "default",
    "B2": "default",
    "M0": "tuned",
    "M1": "tuned",
    "M2": "platt",
    "M3": "platt",
    "M4": "platt",
}


def summarize_actions(actions, y, approve, block, su):
    direct = actions == "BLOCK"
    challenge = actions == "STEP_UP"
    passed = actions == "APPROVE"
    return {
        "approved": int(passed.sum()),
        "blocked": int(direct.sum()),
        "step_up": int(challenge.sum()),
        "tp": int((direct & y).sum()),
        "fp": int((direct & ~y).sum()),
        "fn": int((passed & y).sum()),
        "tn": int((passed & ~y).sum()),
        "step_up_frauds": int((challenge & y).sum()),
        "step_up_legitimate": int((challenge & ~y).sum()),
        "cost": {
            "missed_fraud": float(approve[passed].sum()),
            "false_blocks": float(block[direct].sum()),
            "fees": int(challenge.sum()) * su["c_su"],
            "missed_after_step": (1 - su["r"]) * float(approve[challenge].sum()),
            "abandonment": su["a"] * float(block[challenge].sum()),
        },
    }


def measure(decisions, truth, config):
    """Join already fixed actions with labels by exact chronological keys, once."""
    if "isFraud" in decisions.columns or not decisions.select(KEYS).equals(truth.select(KEYS)):
        raise ValueError("Expected label-free decisions on the exact evaluation keys")
    if decisions["TransactionID"].n_unique() != len(decisions):
        raise ValueError("Duplicate transaction ID")
    labels = truth["isFraud"].to_numpy()
    su = config["step_up"]
    approve, block = action_costs(labels, decisions["TransactionAmt"], config["cost_matrix"])
    y = labels.astype(bool)
    times = decisions["TransactionDT"].to_numpy()
    ranking = {
        k: ranking_metrics(y, decisions[k], max_fpr=config["baseline"]["max_fpr"])
        for k in dict.fromkeys(SCORES.values())
    }
    policies, losses = {}, {}
    for name, score in SCORES.items():
        actions = decisions[name].to_numpy()
        if name != "M4" and (actions == "STEP_UP").any():
            raise ValueError("Only M4 permits verification")
        loss = simulation_loss(actions, approve, block, su)
        losses[name] = loss
        policies[name] = {
            "score": score,
            "threshold": THRESHOLDS.get(name),
            **summarize_actions(actions, y, approve, block, su),
            "total": float(loss.sum()),
        }

    # Identical ordered timestamps, block boundaries and seed for every pair.
    options = dict(seed=config["seed"], **config["bootstrap"])
    pairs = [("B2", k) for k in SCORES if k != "B2"]
    pairs += [("B1", "B2"), ("B1", "M0"), ("M0", "M1"), ("M1", "M2"), ("M2", "M3"), ("M3", "M4")]
    contrasts = {}
    for ref, cand in pairs:
        stats, _ = paired_block_bootstrap(times, losses[ref], losses[cand], **options)
        ci = stats["intervals"]
        policies[ref]["interval"] = ci["reference"]
        policies[cand]["interval"] = ci["candidate"]
        contrasts[f"{ref}-{cand}"] = {
            "savings": float((losses[ref] - losses[cand]).sum()),
            **ci["savings"],
        }
    summary = {
        "rows": len(y),
        "frauds": int(y.sum()),
        "scores": ranking,
        "policies": policies,
        "comparisons": contrasts,
        "bootstrap": {
            **options,
            "blocks": stats["blocks"],
            "last_block_rows": stats["last_block_rows"],
        },
    }
    table = decisions.with_columns(
        truth["isFraud"], *[pl.Series(f"loss_{name}", v) for name, v in losses.items()]
    )
    return summary, table
