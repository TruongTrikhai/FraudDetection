"""Signed LightGBM contributions: ranking, localization and consistency checks."""

from math import fsum
from unittest.mock import Mock

import numpy as np
import pytest

from app.day17 import verify_response
from app.explainer import LABELS, RAW_TOLERANCE, explain, summarize
from app.feature_store import FEATURES
from app.schemas import MODEL_FIELDS


def test_positive_only_ranking_excludes_bias_and_preserves_signed_remainder():
    names = ("C1", "V2", "TransactionAmt", "id_30", "D1", "ProductCD", "DeviceInfo")
    # The largest magnitudes are the bias and a negative feature. Neither is a reason.
    values = np.array([-9, 0.5, 1, 0.75, 0.5, 0, -1, 12])
    result = summarize(names, values, fsum(values))
    assert [r.feature for r in result.reasons] == ["TransactionAmt", "id_30", "V2"]
    assert [r.code for r in result.reasons] == ["TransactionAmt", "ANONYMOUS", "ANONYMOUS"]
    assert [r.contribution for r in result.reasons] == [1, 0.75, 0.5]
    assert result.reasons[0].label == "Transaction amount"
    assert all("Anonymous feature" in reason.label for reason in result.reasons[1:])
    assert result.base_value == 12
    assert result.other_contribution == -9.5
    assert result.raw_score == 4.75


@pytest.mark.parametrize(
    ("values", "names"),
    [
        ([-1, 0, 0, 9], []),
        ([0, -1, 1e-15, -1], ["C3"]),
        ([1, 0, 1, 0], ["C1", "C3"]),
        ([0.1, 0.1, 0.1, 0.1], ["C1", "C2", "C3"]),
    ],
)
def test_never_pad_or_round_reasons(values, names):
    result = summarize(("C1", "C2", "C3"), np.array(values), fsum(values))
    assert [item.feature for item in result.reasons] == names
    parts = [
        result.base_value,
        result.other_contribution,
        *(r.contribution for r in result.reasons),
    ]
    assert fsum(parts) == pytest.approx(result.raw_score)


def test_all_engineered_features_have_labels_but_are_not_model_inputs():
    assert len(FEATURES) == len({LABELS[name] for name in FEATURES}) == 58
    assert set(FEATURES).isdisjoint(MODEL_FIELDS)
    names = ("uid_txn_count_1h", "device_amt_over_max_7d", "product_mean_amt_all")
    result = summarize(names, np.array([3, 2, 1, -4]), 2.0)
    assert [r.code for r in result.reasons] == list(names)
    assert [r.label for r in result.reasons] == [
        "Transaction count for this UID in the past hour",
        "Current amount divided by the maximum amount for this device in the past 7 days",
        "Average amount for this product group across all prior events",
    ]


@pytest.mark.parametrize(
    ("values", "score"),
    [
        ([1], 1),
        ([1, 2, 3], 6),
        ([[1, 2]], 3),
        ([np.nan, 1], 1),
        ([1, np.inf], 1),
        ([1, 2], np.nan),
        ([1, 2], 1),
        ([0, 0], RAW_TOLERANCE),
        ([1e8, 0], 1e8 + 1e-6),
    ],
)
def test_rejects_bad_shapes_nonfinite_values_and_inconsistent_totals(values, score):
    with pytest.raises(ValueError):
        summarize(("V1",), np.array(values), score)


def test_explain_uses_same_row_for_margin_and_contributions():
    model = Mock()
    row = np.zeros((1, len(MODEL_FIELDS)), dtype=np.float32)
    values = np.zeros((1, row.shape[1] + 1))
    values[0, 0], values[0, -1] = 0.75, -0.75
    model.predict.side_effect = [np.array([0.0]), values]
    result = explain(model, row, 0.5)
    assert result.reasons[0].feature == "TransactionDT"
    margin_call, shap_call = model.predict.call_args_list
    assert margin_call.args[0] is shap_call.args[0] is row
    assert margin_call.kwargs["raw_score"] and shap_call.kwargs["pred_contrib"]
    assert verify_response(result.model_dump(), values[0], 0.0) == 0
    bad = result.model_dump()
    bad["reasons"][0]["feature"] = "C4"
    with pytest.raises(ValueError, match="ranking"):
        verify_response(bad, values[0], 0.0)


def test_matching_sum_does_not_excuse_inconsistent_probability():
    model = Mock()
    row = np.zeros((1, len(MODEL_FIELDS)))
    model.predict.side_effect = [np.array([0.0]), np.zeros((1, row.shape[1] + 1))]
    with pytest.raises(ValueError, match="probability"):
        explain(model, row, 0.85)
