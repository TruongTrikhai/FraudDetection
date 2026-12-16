"""Protect the public demo boundary and the shared M4 contract."""

import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.demo import TOTAL, DemoScorer, record, transactions
from app.main import create_app
from app.playback import compare_costs, current_run, snapshot, status
from app.schemas import Transaction
from deploy.publish import package
from fraud_detection.config import load_config


def test_public_bundle_is_small_and_excludes_private_inputs(tmp_path):
    files = package(tmp_path)
    assert files == {"README.md", "index.html", "demo.js", "style.css", "replay.js"}
    js = (tmp_path / "replay.js").read_text(encoding="utf-8")
    demo = json.loads(js.removeprefix("const replay = ").removesuffix(";"))
    assert len(demo["rows"]) == TOTAL
    assert all(
        set(row) == {"amount", "prior", "risk", "action", "weights", "base"} for row in demo["rows"]
    )
    assert not any(p.startswith(("artifacts/", "reports/", "data/", ".git/")) for p in files)
    assert not any(p.endswith((".parquet", ".sqlite3", ".csv", ".json")) for p in files)
    assert sum((tmp_path / p).stat().st_size for p in files) < 500_000


def test_space_is_reproducible_with_no_model_and_no_labels(tmp_path):
    data, total, ref, state = snapshot(record(tmp_path))
    assert total == len(data) == TOTAL and state == "complete"
    assert sum(ref) == 1000
    assert data.action.value_counts().to_dict() == {"APPROVE": 231, "STEP_UP": 193, "BLOCK": 56}
    assert data.prior_hour.tolist() == [i // 80 for i in range(TOTAL)]
    assert data.equals(snapshot(record(tmp_path))[0])
    assert data.at[1, "action"] == data.at[TOTAL, "action"] == "BLOCK"
    assert json.loads(data.at[TOTAL, "explanation"])["raw_score"] == pytest.approx(2.1)
    cfg = load_config()
    assert compare_costs(data, cfg["cost_matrix"], cfg["step_up"])["changed"] == 0


def test_demo_contract_and_redis_history(monkeypatch, tmp_path, store):
    monkeypatch.setenv("FRAUD_DEMO", "1")
    monkeypatch.setattr("app.main.load_scorer", Mock(side_effect=AssertionError))
    sample = list(transactions(2**42 - 1))
    scorer = DemoScorer()
    with TestClient(create_app(store=store, log_dir=tmp_path)) as client:
        assert client.get("/health").json()["mode"] == "synthetic"
        for prior, raw in enumerate(sample[::80]):
            assert "isFraud" not in raw
            Transaction.model_validate(raw)
            result = client.post("/score", json=raw)
            assert result.status_code == 200
            history = result.json()["history"]
            assert history["uid_txn_count_1h"] == prior
            assert scorer.score(raw, history).model_dump() == result.json()
        assert client.post("/score", json=sample[0]).status_code == 409
        assert client.post("/score", json=dict(sample[1], isFraud=True)).status_code == 422


def test_simulator_marks_failure_without_retry(tmp_path):
    connection = Mock()
    connection.getresponse.return_value.status = 503
    with pytest.raises(RuntimeError, match="503"):
        record(tmp_path, connection)
    assert status(current_run(tmp_path)) == "failed"
    connection.request.assert_called_once()
