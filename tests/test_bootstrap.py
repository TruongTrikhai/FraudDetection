import numpy as np
import pytest
from polars.testing import assert_frame_equal

from fraud_detection.bootstrap import paired_block_bootstrap

PARAMS = dict(block_seconds=10, resamples=200, confidence=0.95, seed=42)


def test_paired_bootstrap_matches_manual_resampling_of_entire_blocks():
    # First block has ties, second starts exactly at the boundary, third is partial.
    t = [4, 4, 13, 14, 23, 35]
    ref = np.array([1, 3, 2, 4, 6, 12])
    cand = np.array([3, 2, 3, 0, 4, 2])
    blocks = [[0, 1, 2], [3, 4], [5]]
    summary, draws = paired_block_bootstrap(t, ref, cand, **PARAMS)
    assert summary["blocks"] == 3
    assert summary["last_block_rows"] == 1
    expected = []
    for sample in np.random.default_rng(42).integers(0, 3, (200, 3)):
        rows = [i for j in sample for i in blocks[j]]
        a, b = ref[rows].mean() * len(t), cand[rows].mean() * len(t)
        expected.append([a, b, a - b])
    np.testing.assert_allclose(draws.to_numpy(), expected, atol=1e-12)
    for i, name in enumerate(["reference", "candidate", "savings"]):
        lo, hi = np.percentile(np.array(expected)[:, i], [2.5, 97.5])
        assert summary["intervals"][name] == pytest.approx({"low": lo, "high": hi})
    again, same = paired_block_bootstrap(t, ref, cand, **PARAMS)
    assert summary == again
    assert_frame_equal(same, draws)


def test_pairing_preserves_constant_savings_with_variable_volume():
    summary, draws = paired_block_bootstrap(
        [0, 1, 10, 20], [8, 8, 90, 18], [5, 5, 87, 15], **PARAMS
    )
    assert summary["intervals"]["savings"] == pytest.approx({"low": 12, "high": 12})
    np.testing.assert_allclose(draws["savings"], 12)
    assert draws["candidate"].n_unique() > 1


@pytest.mark.parametrize(
    ("t", "loss", "settings"),
    [
        ([1, 2], [1, 1], {}),
        ([10, 9], [1, 1], {}),
        ([1.5, 11], [1, 1], {}),
        ([0, 10], [1], {}),
        ([0, 10], [-1, 1], {}),
        ([0, 10], [1, np.inf], {}),
        ([0, 10], [1, 1], {"confidence": 0}),
        ([0, 10], [1, 1], {"block_seconds": 0}),
        ([0, 10], [1, 1], {"resamples": 1}),
    ],
)
def test_invalid_bootstrap(t, loss, settings):
    with pytest.raises(ValueError):
        paired_block_bootstrap(t, loss, [0, 1], **(PARAMS | settings))
