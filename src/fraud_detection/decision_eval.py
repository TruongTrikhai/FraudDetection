"""Reproduce Day 10 forward probabilities and measure two policies on identical rows."""

import numpy as np

from fraud_detection.bootstrap import paired_block_bootstrap
from fraud_detection.calibration import apply_calibrator, verify_fit, windows
from fraud_detection.evaluate import action_costs, cost_breakdown
from fraud_detection.threshold import select_threshold, threshold_curve


def forward_platt(data, *, trainer=None, saved=None):
    """Fold zero is in-sample and reserved exclusively for fitting the fixed policy."""
    if (trainer is None) == (saved is None):
        raise ValueError("Provide either a GPU trainer or saved fold models")
    x = data["lightgbm"].to_numpy()
    y = data["isFraud"].to_numpy()
    periods = windows(data["TransactionDT"])
    if saved is not None and len(saved) != len(periods):
        raise ValueError("Unexpected number of fold models")
    fold = np.zeros(len(x), dtype=np.int32)
    p = np.empty(len(x), dtype=float)
    models = []
    for i, (start, end) in enumerate(periods, 1):
        model = trainer.fit("platt", x[:start], y[:start]) if trainer is not None else saved[i - 1]
        if model["method"] != "platt":
            raise ValueError("Expected Platt on each fold")
        verify_fit(model, x[:start], y[:start])
        models.append(model)
        if i == 1:
            p[:start] = apply_calibrator(model, x[:start])
        p[start:end] = apply_calibrator(model, x[start:end])
        fold[start:end] = i
    return p, fold, models


def summarize(y, amount, blocked, cm):
    tp = int(np.count_nonzero(y & blocked))
    fp = int(blocked.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return {
        "blocked": tp + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "fpr": fp / (tn + fp) if tn + fp else None,
        "cost": cost_breakdown(y, blocked, amount, cm),
    }


def compare_policies(data, scores, fold, dynamic_blocks, config):
    """Choose M2 on the first prefix once. Only subsequent rows contribute to metrics."""
    cm = config["cost_matrix"]
    y = data["isFraud"].to_numpy().astype(bool)
    amounts = data["TransactionAmt"].to_numpy()
    warmup = fold == 0
    testable = ~warmup
    fixed = select_threshold(threshold_curve(y[warmup], scores[warmup], amounts[warmup], cm))
    m2 = scores[testable] >= fixed
    m3 = dynamic_blocks[testable]
    y, amounts = y[testable], amounts[testable]
    approve, block = action_costs(y, amounts, cm)
    ref, cand = (np.where(b, block, approve) for b in (m2, m3))
    stats, _ = paired_block_bootstrap(
        data["TransactionDT"].to_numpy()[testable],
        ref,
        cand,
        seed=config["seed"],
        **config["bootstrap"],
    )
    periods = []
    for i in np.unique(fold[testable]):
        mask = fold[testable] == i
        periods.append(
            {
                "fold": int(i),
                "rows": int(mask.sum()),
                "frauds": int(y[mask].sum()),
                "m2": float(ref[mask].sum()),
                "m3": float(cand[mask].sum()),
                "savings": float((ref[mask] - cand[mask]).sum()),
            }
        )
    result = {
        "threshold": fixed,
        "m2": summarize(y, amounts, m2, cm),
        "m3": summarize(y, amounts, m3, cm),
        "changed_to_block": int((~m2 & m3).sum()),
        "changed_to_approve": int((m2 & ~m3).sum()),
        "savings": float((ref - cand).sum()),
        "bootstrap": stats,
        "folds": periods,
    }
    return result, (m2, m3, ref, cand)
