"""FastAPI integration tests with real Redis and a deterministic model substitute."""

from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError

from app.decision_log import STAGES, LogUnavailable
from app.main import create_app
from app.schemas import MODEL_FIELDS, Transaction
from app.scoring import Scorer, load_scorer
from fraud_detection.config import load_config
from fraud_detection.ingest import TEXT_FIELDS

RAW = {
    "TransactionID": 1,
    "TransactionDT": 86400,
    "TransactionAmt": 100,
    "ProductCD": "W",
    "card1": 101,
    "addr1": 202,
    "D1": 1,
    "DeviceInfo": "device",
}


@pytest.fixture
def scorer():
    model = Mock()
    model.num_feature.return_value = 432
    model.predict.return_value = np.array([0.25])

    def predict(matrix, *, num_threads, raw_score=False, pred_contrib=False):
        p = model.predict.return_value
        if raw_score:
            return np.log(p / (1 - p))
        if pred_contrib:
            contributions = np.zeros((1, matrix.shape[1] + 1))
            contributions[0, MODEL_FIELDS.index("TransactionAmt")] = 0.5
            contributions[0, -1] = np.log(p[0] / (1 - p[0])) - 0.5
            return contributions
        return p

    model.predict.side_effect = predict
    encoder = {
        "columns": list(MODEL_FIELDS),
        "categories": {name: ["W", "Z"] for name in TEXT_FIELDS},
    }
    return Scorer(
        model, encoder, {"method": "platt", "slope": 2.0, "intercept": 0.0}, load_config()
    )


@pytest.fixture
def api(monkeypatch, store, scorer, tmp_path):
    loader = Mock(return_value=scorer)
    monkeypatch.setattr("app.main.load_scorer", loader)
    with TestClient(create_app(store=store, log_dir=tmp_path)) as client:
        yield client
    loader.assert_called_once()


def test_contract_and_health(api):
    assert api.get("/health").json() == {"status": "ok", "policy": "M4", "redis": "ok"}
    schema = api.get("/openapi.json").json()["components"]["schemas"]["Transaction"]
    assert set(schema["properties"]) == {"TransactionID", *MODEL_FIELDS}
    assert len(schema["properties"]) == 433
    assert set(schema["required"]) == {"TransactionID", "TransactionDT", "TransactionAmt"}
    assert schema["additionalProperties"] is False


def test_api_persists_only_accepted_decisions_with_stage_durations(
    tmp_path, scorer, store, monkeypatch
):
    monkeypatch.setattr("app.main.load_scorer", lambda folder: scorer)
    with TestClient(create_app(store=store, log_dir=tmp_path)) as client:
        accepted = client.post("/score", json=RAW).json()
        assert client.post("/score", json=RAW).status_code == 409
        assert client.post("/score", json={**RAW, "isFraud": 1}).status_code == 422
        scorer.model.predict.return_value = np.array([np.nan])
        assert client.post("/score", json={**RAW, "TransactionID": 2}).status_code == 503

    log = pl.read_parquet(tmp_path / "*.parquet")
    assert log.height == 1
    assert not set(log.columns) & {"DeviceInfo", "card1", "addr1", "D1", "uid", "isFraud"}
    row = log.row(0, named=True)
    for key in ("TransactionID", "action", "fraud_probability", "expected_costs_usd", "history"):
        assert row[key] == accepted[key]
    assert row["reasons"] == accepted["explanation"]["reasons"]
    assert all(np.isfinite(row[name]) and row[name] >= 0 for name in STAGES)
    assert row["feature_store_ms"] >= row["redis_ms"] > 0
    assert row["recorded_at"].tzinfo is not None


def test_log_unavailable_prevents_redis_mutation(api, store, scorer, monkeypatch):
    log = api.app.state.decision_log
    monkeypatch.setattr(log, "check", Mock(side_effect=LogUnavailable("DECISION_LOG_UNAVAILABLE")))
    assert api.get("/health").status_code == 503
    assert api.post("/score", json=RAW).status_code == 503
    assert not list(store.client.scan_iter(match=store.namespace + ":*"))
    scorer.model.predict.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        {"TransactionAmt": -1},
        {"TransactionAmt": "100"},
        {"TransactionAmt": True},
        {"TransactionAmt": None},
        {"TransactionAmt": 1e-99},
        {"TransactionID": -1},
        {"TransactionDT": 1.5},
        {"TransactionDT": 2**53},
        {"D1": 2.25},
        {"addr1": 2**24 + 1},
        {"ProductCD": 1},
        {"V1": 1e100},
        {"uid": "already-built"},
        {"isFraud": 1},
        {"uid_txn_count_1h": 999},
        {"split": "train"},
    ],
)
def test_reject_unsafe_or_derived_fields(bad):
    with pytest.raises(ValidationError):
        Transaction.model_validate(RAW | bad)


def test_rejected_inputs_never_reach_redis_or_model(api, store, scorer):
    for body in (b'{"TransactionID": 1, "TransactionDT": 0, "TransactionAmt": NaN}', b"{}"):
        response = api.post("/score", content=body, headers={"content-type": "application/json"})
        assert response.status_code == 422
    response = api.post("/score", json=RAW | {"uid": "not-to-be-echoed"})
    assert response.status_code == 422
    assert "not-to-be-echoed" not in response.text
    assert not list(store.client.scan_iter(match=store.namespace + ":*"))
    scorer.model.predict.assert_not_called()


@pytest.mark.parametrize(
    ("probability", "action"), [(0.01, "APPROVE"), (0.25, "STEP_UP"), (0.9, "BLOCK")]
)
def test_calibrate_and_decide_m4(api, scorer, probability, action):
    scorer.model.predict.return_value = np.array([probability])
    response = api.post("/score", json=RAW | {"V339": -7.5, "id_38": "Z"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=utf-8"
    result = response.json()
    assert result["TransactionID"] == 1 and result["policy"] == "M4"
    assert result["raw_probability"] == probability
    calibrated = probability**2 / (probability**2 + (1 - probability) ** 2)
    assert result["fraud_probability"] == pytest.approx(calibrated)
    assert result["action"] == action
    explanation = result["explanation"]
    assert explanation["raw_score"] == pytest.approx(np.log(probability / (1 - probability)))
    assert explanation["base_value"] + 0.5 == pytest.approx(explanation["raw_score"])
    assert explanation["reasons"] == [
        {
            "code": "TransactionAmt",
            "feature": "TransactionAmt",
            "label": "Transaction amount",
            "contribution": 0.5,
        }
    ]
    costs = result["expected_costs_usd"]
    assert costs[action] == min(costs.values())
    assert costs["APPROVE"] == pytest.approx(calibrated * 100)
    assert costs["BLOCK"] == pytest.approx((1 - calibrated) * 20)
    assert costs["STEP_UP"] == pytest.approx(1 + 0.3 * costs["APPROVE"] + 0.05 * costs["BLOCK"])
    matrix = scorer.model.predict.call_args.args[0]
    assert matrix.shape == (1, 432) and matrix.dtype == np.float32
    assert matrix[0, MODEL_FIELDS.index("ProductCD")] == 0
    assert matrix[0, MODEL_FIELDS.index("id_38")] == 1
    assert matrix[0, MODEL_FIELDS.index("V339")] == -7.5
    assert np.isnan(matrix[0, MODEL_FIELDS.index("DeviceInfo")])
    assert np.isnan(matrix[0, MODEL_FIELDS.index("V1")])


def test_missing_uid_and_zero_amount(api):
    result = api.post(
        "/score", json={"TransactionID": 0, "TransactionDT": 0, "TransactionAmt": 0}
    ).json()
    assert result["history"] == {
        "is_missing_uid": True,
        "is_new_uid": None,
        "uid_txn_count_1h": None,
    }
    assert result["action"] == "APPROVE"


def test_redis_guards_history_before_scoring(api, scorer):
    response = api.post("/score", json=RAW).json()
    assert response["history"]["is_new_uid"] is True
    assert response["history"]["uid_txn_count_1h"] == 0
    duplicate = api.post("/score", json=RAW)
    assert duplicate.status_code == 409 and duplicate.json()["detail"] == "DUPLICATE_TRANSACTION"
    late = api.post("/score", json=RAW | {"TransactionID": 2, "TransactionDT": 86399})
    assert late.status_code == 409 and late.json()["detail"] == "OUT_OF_ORDER"
    tied = api.post("/score", json=RAW | {"TransactionID": 2}).json()
    assert tied["history"] == response["history"]
    next_row = api.post("/score", json=RAW | {"TransactionID": 3, "TransactionDT": 86401}).json()
    assert next_row["history"]["uid_txn_count_1h"] == 2
    assert next_row["history"]["is_new_uid"] is False
    assert scorer.model.predict.call_count == 9  # Probability, margin and SHAP per accepted row.


def test_redis_outage_does_not_issue_a_decision(api, store, scorer, monkeypatch):
    offline = Mock(side_effect=RedisConnectionError("private connection info"))
    monkeypatch.setattr(store.client, "ping", offline)
    monkeypatch.setattr(store, "process", offline)
    for result in (api.get("/health"), api.post("/score", json=RAW)):
        assert result.status_code == 503
        assert result.json() == {"detail": "REDIS_UNAVAILABLE"}
    monkeypatch.setattr(store, "process", Mock(side_effect=ResponseError("HISTORY_EXPIRED")))
    response = api.post("/score", json=RAW)
    assert response.status_code == 503 and response.json()["detail"] == "HISTORY_EXPIRED"
    scorer.model.predict.assert_not_called()


def test_failed_inference_cannot_replay_or_approve(api, scorer):
    scorer.model.predict.return_value = np.array([np.nan])
    response = api.post("/score", json=RAW)
    assert response.status_code == 503
    assert response.json() == {"detail": "SCORING_FAILED_AFTER_RECORDING"}
    assert api.post("/score", json=RAW).status_code == 409
    scorer.model.predict.assert_called_once()


def test_invalid_explanation_cannot_issue_a_decision(api, scorer):
    scorer.model.predict.side_effect = [np.array([0.5]), np.array([0.0]), np.ones((1, 433))]
    response = api.post("/score", json=RAW)
    assert response.status_code == 503
    assert response.json() == {"detail": "SCORING_FAILED_AFTER_RECORDING"}
    assert api.post("/score", json=RAW).status_code == 409


def test_missing_or_modified_artifacts_fail_before_serving(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_scorer(tmp_path)
    (tmp_path / "lightgbm.txt").write_text("wrong model", encoding="utf-8")
    with (
        pytest.raises(ValueError, match="checksum mismatch"),
        TestClient(create_app(directory=tmp_path)),
    ):
        pytest.fail("Startup must fail when the model has changed")
