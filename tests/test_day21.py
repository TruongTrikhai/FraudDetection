"""Exercise playback on synthetic transactions without reading private Kaggle files."""

import json
import sqlite3
import sys
from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import replay
from app.decision_engine import decide_three
from app.playback import amount_psi, compare_costs, current_run, snapshot, status
from app.schemas import MODEL_FIELDS
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from src.stream_simulator import reconcile, send


@pytest.fixture
def events():
    return pl.DataFrame(
        {
            "TransactionID": [10, 11, 12],
            "TransactionDT": [100, 100, 101],
            "TransactionAmt": pl.Series([99.95, 20, 150], dtype=pl.Float32),
            "card1": [33] * 3,
            "addr1": [2] * 3,
            "D1": [0] * 3,
            "DeviceInfo": ["device"] * 3,
            "ProductCD": ["W"] * 3,
            "tuned": [0.0, 0.5, 0.999],
            "platt": [0.0, 0.5, 0.999],
            "M4": ["APPROVE", "STEP_UP", "BLOCK"],
            "bucket": [2, 1, 3],
        }
    )


def session(events, tmp_path, store):
    api = FastAPI()
    api.state.store = store
    path = replay.new_run(tmp_path, len(events), [0, 5, 5])
    replay.attach_replay(api, events, {12: '{"reasons":[]}'}, path)
    return TestClient(api), path


def test_api_orders_ties_before_redis_and_records_each_event_once(events, tmp_path, store):
    client, path = session(events, tmp_path, store)
    first, second, third = events.select(replay.WIRE).to_dicts()
    with client:
        for invalid in [[], [dict(first, isFraud=1)], [dict(first, M4="APPROVE")]]:
            assert client.post("/replay", json=invalid).status_code == 422
        for wrong in [[second], [first, third], [dict(first, TransactionAmt=12.0)]]:
            assert client.post("/replay", json=wrong).status_code == 409
        assert snapshot(path)[0].empty
        assert client.post("/replay", json=[first]).json() == {"accepted": 1, "position": 1}
        assert client.post("/replay", json=[first]).status_code == 409
        assert client.post("/replay", json=[second, third]).json() == {"accepted": 2, "position": 3}
        assert client.post("/replay", json=[third]).status_code == 409
    replay.finish(path, "complete")
    assert path == current_run(tmp_path)
    rows, total, _, state = snapshot(path)
    assert total == len(rows) == 3 and state == "complete"
    assert rows["prior_hour"].tolist() == [0, 0, 2]
    assert not {"id", "isFraud", "TransactionID"}.intersection(rows.columns)
    assert rows.explanation.notna().tolist() == [False, False, True]
    assert reconcile(events, path) == {"APPROVE": 1, "BLOCK": 1, "STEP_UP": 1}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE events SET amount=0 WHERE seq=2")
    with pytest.raises(ValueError, match="mismatch"):
        reconcile(events, path)


def test_no_retry_after_partial_redis_failure(events, tmp_path):
    store = Mock()
    store.process_batch.side_effect = RuntimeError("connection lost")
    client, path = session(events, tmp_path, store)
    with client:
        for _ in range(2):
            assert (
                client.post("/replay", json=events.select(replay.WIRE).to_dicts()).status_code
                == 503
            )
    store.process_batch.assert_called_once()
    assert snapshot(path)[0].empty


def test_wire_keeps_float32_and_never_sends_a_label_or_expected_decision(events):
    connection = Mock()
    reply = connection.getresponse.return_value
    reply.status = 200
    reply.read.side_effect = [b'{"accepted":2,"position":2}', b'{"accepted":1,"position":3}']
    assert send(events.with_columns(isFraud=pl.lit(1)), connection, 2, 0) == 2
    wire = [r for c in connection.request.call_args_list for r in json.loads(c.args[2])]
    assert wire == events.select(replay.WIRE).to_dicts()
    reply.read.side_effect = [b'{"accepted":2,"position":3}']
    with pytest.raises(RuntimeError, match="acknowledgement"):
        send(events, connection, 2, 0)


@pytest.mark.parametrize("size,rate", [(0, 0), (257, 0), (1, -1), (2, float("inf"))])
def test_reject_bad_controls(events, size, rate):
    with pytest.raises(ValueError):
        send(events, Mock(), size, rate)


def test_only_blocked_rows_use_shap_without_repredicting(events, tmp_path):
    features = events.select(
        "TransactionID",
        *[
            # The raw M4 field is distinct from the saved policy with the same name.
            pl.col(name) if name in replay.RAW_FIELDS else pl.lit(0.0).alias(name)
            for name in MODEL_FIELDS
        ],
    )
    features.with_columns(isFraud=pl.lit(99)).write_parquet(tmp_path / "merged.parquet")
    (tmp_path / "encoder.json").write_text(
        json.dumps(
            {"columns": MODEL_FIELDS, "categories": {"DeviceInfo": ["device"], "ProductCD": ["W"]}}
        ),
        encoding="utf-8",
    )
    model = Mock()
    values = np.zeros((1, len(MODEL_FIELDS) + 1))
    values[0, 0] = np.log(999.0)
    model.predict.return_value = values
    result = replay.blocked_shap(events, tmp_path, tmp_path, model)
    assert list(result) == [12]
    model.predict.assert_called_once()
    assert model.predict.call_args.kwargs["pred_contrib"] is True
    assert model.predict.call_args.args[0].shape == (1, len(MODEL_FIELDS))
    values[0, 0] += 1
    with pytest.raises(ValueError, match="reconstruct"):
        replay.blocked_shap(events, tmp_path, tmp_path, model)


def test_reject_tampered_source_before_reading_transactions(tmp_path):
    (tmp_path / "actions.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        replay.load_stream(tmp_path, tmp_path, None)


def test_scenarios_compare_like_for_like_and_leave_decisions_unchanged():
    cfg = load_config()
    p = np.linspace(0, 1, 101)
    amount = np.full_like(p, 100.0)
    original = decide_three(p, amount, cfg["cost_matrix"], cfg["step_up"])
    data = pd.DataFrame({"probability": p, "amount": amount, "action": original})
    reference = compare_costs(data, cfg["cost_matrix"], cfg["step_up"])
    assert reference["changed"] == 0
    assert reference["current_cost"] == reference["scenario_cost"]
    scenario = compare_costs(data, dict(cfg["cost_matrix"], false_positive_base=30), cfg["step_up"])
    assert scenario["changed"] > 0
    assert scenario["current_cost"] > scenario["scenario_cost"]
    assert np.array_equal(data.action, original)


def test_amount_psi_fixed_bins_including_unseen_and_tiny_buckets():
    score, train, current = amount_psi([0, 1, 1], [1, 1, 1, 2])
    np.testing.assert_allclose(train, [0, 0.5, 0.5])
    np.testing.assert_allclose(current, [0, 0.75, 0.25])
    assert score == pytest.approx(0.25 * np.log(3))
    assert amount_psi([1, 1], [0, 1])[0] == 0
    assert amount_psi([1, 20000], [1, 2])[0] > 0.2


def test_run_isolation_and_read_only_dashboard(tmp_path):
    path = replay.new_run(tmp_path, 10, [1])
    replay.finish(path, "failed")
    assert status(path) == "failed"
    other = replay.new_run(tmp_path, 1, [1])
    assert current_run(tmp_path) == other
    replay.finish(other, "complete")
    with pytest.raises(ValueError, match="size"):
        snapshot(other)
    (tmp_path / "current.txt").write_text("../other.sqlite3", encoding="ascii")
    with pytest.raises(ValueError, match="pointer"):
        current_run(tmp_path)


def test_dashboard_renders_local_snapshot(tmp_path, monkeypatch):
    pytest.importorskip("streamlit", reason="Install the dashboard dependency group")
    from streamlit.testing.v1 import AppTest

    path = replay.new_run(tmp_path, 1, [2, 3])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO events VALUES (1,42,100,5,0.02,0.03,'APPROVE',0,1,NULL)")
    replay.finish(path, "complete")
    before = sha256(path)
    monkeypatch.setattr(sys, "argv", ["dashboard.py", "--report-dir", str(tmp_path)])
    app = AppTest.from_file(str(replay.ROOT / "app/dashboard.py"), default_timeout=20).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Luồng giao dịch",
        "SHAP",
        "Ma trận chi phí",
        "Drift",
    ]
    assert before == sha256(path)
