import json
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import optuna
import polars as pl
import pytest

from fraud_detection import day09
from fraud_detection.baselines import read_slice
from fraud_detection.config import load_config
from fraud_detection.day02 import sha256
from fraud_detection.day09 import reproduce, select_models
from fraud_detection.tuning import MODELS, TrainingData, recipe, score_fold, tune, windows


@pytest.fixture
def raw():
    # Poisoned amounts and targets in Test must never be passed to a model or metric.
    return pl.DataFrame(
        {
            "TransactionID": range(400),
            "TransactionDT": [i // 2 for i in range(400)],
            "TransactionAmt": [20.0, 10.0, 5.0, 32.0, 4.0] * 64 + [-1.0] * 80,
            "ProductCD": ["W", "C"] * 140 + ["CAL"] * 40 + ["TEST"] * 80,
            "isFraud": [0, 0, 0, 1, 0, 0, 1, 0] * 40 + [9] * 80,
        }
    )


def test_gpu_training_is_explicit_for_every_recipe(monkeypatch):
    monkeypatch.setenv("FRAUD_TRAIN_DEVICE", "gpu")
    config = load_config()
    for name in MODELS:
        settings = recipe(name, {}, config)
        if name == "catboost":
            assert settings["task_type"] == "GPU" and settings["devices"] == "0"
        else:
            assert settings["device_type"] == "gpu"
            assert settings["gpu_device_id"] == settings["gpu_platform_id"] == 0
    monkeypatch.setenv("FRAUD_TRAIN_DEVICE", "invalid")
    with pytest.raises(ValueError, match="FRAUD_TRAIN_DEVICE"):
        load_config()


def test_gpu_catboost_builds_bins_from_raw_fit_only(raw):
    data = TrainingData(raw[:280], raw[280:320])
    config = {**load_config(), "train_device": "gpu"}
    params = recipe("catboost", {"iterations": 10}, config)
    with patch("fraud_detection.tuning.cb.CatBoostClassifier") as model:
        model.return_value.predict_proba.return_value = np.zeros((40, 2))
        model.return_value.get_tree_leaf_counts.return_value = np.array([4])
        data.fit_predict("catboost", params)
        model.assert_called_once_with(**params)
        model.return_value.fit.assert_called_once_with(data.x, data.y)
        assert data.pool is None


def test_expansion_keeps_entire_seconds_and_fits_vocabulary_per_fold(raw):
    train = raw.head(278)
    folds = windows(train)
    assert [f.fit_end for f in folds] == [82, 138, 194]
    assert [f.end for f in folds] == [folds[1].threshold_end, folds[2].threshold_end, len(train)]
    for fold in folds:
        for cut in (fold.fit_end, fold.threshold_end, fold.end):
            assert cut % 2 == 0
    f = folds[0]
    future = train[f.fit_end : f.end].with_columns(ProductCD=pl.lit("future"))
    data = TrainingData(train[: f.fit_end], future)
    assert data.encoder["categories"]["ProductCD"] == ["C", "W"]
    assert np.isnan(data.future[:, data.encoder["columns"].index("ProductCD")]).all()
    with pytest.raises(ValueError, match="chronological"):
        windows(train.reverse())
    with pytest.raises(ValueError, match="seconds"):
        windows(train.with_columns(TransactionDT=0))
    with pytest.raises(ValueError, match="classes"):
        windows(train.with_columns(isFraud=0))
    with pytest.raises(ValueError, match="strictly precede"):
        TrainingData(train, train.tail(10))


def test_threshold_is_independent_of_future_validation_labels():
    cm = load_config()["cost_matrix"]
    future = pl.DataFrame({"isFraud": [0, 1, 1, 0], "TransactionAmt": [5.0, 7.0, 100.0, 20.0]})
    scores = np.array([0.1, 0.9, 0.4, 0.7])
    result = score_fold(future, scores, 2, cm)
    assert result == {"threshold": 0.5, "cost": 108.0, "rows": 2}
    changed = future.with_columns(isFraud=pl.Series([0, 1, 0, 1]))
    assert score_fold(changed, scores, 2, cm) == {**result, "cost": 0.0}


def test_only_amount_model_gets_exact_training_weights(raw):
    config = load_config()
    config["baseline"]["n_jobs"] = 1
    train = raw.head(280)
    data = TrainingData(train, raw[280:320])
    for name in ("lightgbm", "amount", "lightgbm"):
        data.fit_predict(name, recipe(name, {"iterations": 3}, config))
    assert data.bins["lightgbm"].get_weight() is None
    np.testing.assert_array_equal(data.bins["amount"].get_weight(), train["TransactionAmt"])


def test_sqlite_resume_lock_and_replay_without_test_labels(raw, tmp_path, monkeypatch):
    config = load_config()
    config["baseline"]["n_jobs"] = 1
    data = tmp_path / "merged.parquet"
    raw.reverse().write_parquet(data)
    config["merged_sha256"] = sha256(data)
    out = tmp_path / "out"

    def load_after_lock(merged, index, name):
        if name == "calibration":
            assert (out / "locked_params.json").is_file()
        return read_slice(merged, index, name)

    monkeypatch.setattr(day09, "read_slice", load_after_lock)
    with pytest.raises(ValueError, match="development data"):
        read_slice(data, pl.DataFrame(), "test")
    args = (config, tmp_path, tmp_path, out)
    one = reproduce(*args, batches=1, per_batch=1)
    assert one["mlflow_runs"] == 4
    result = reproduce(*args, batches=2, per_batch=1)
    assert result["mlflow_runs"] == 7
    assert result["train_rows"] == 280 and result["calibration_rows"] == 40
    assert result["evaluation_split"] == "calibration"
    lock = json.loads((out / "locked_params.json").read_text(encoding="utf-8"))
    assert lock["selection_split"] == "train"
    cv = {}
    for name, entry in lock["candidates"].items():
        assert entry["complete"] == (1 if name == "B2" else 2)
        assert len(entry["folds"]) == 3
        cv[name] = sum(f["cost"] for f in entry["folds"]) / 168
        assert cv[name] == pytest.approx(entry["cost_per_row"])
    assert result["winner"] == min(cv, key=cv.get)
    assert list(result["metrics"]) == list(MODELS)
    pred = pl.read_parquet(out / "calibration_predictions.parquet")
    assert pred["TransactionID"].to_list() == list(range(280, 320))
    assert "CAL" not in (out / "encoder.json").read_text(encoding="utf-8")
    with ZipFile(out / "mlruns.zip") as store:
        assert sum(s.endswith("/metrics/cv_cost_per_row") for s in store.namelist()) == 7
        assert sum(s.endswith("/metrics/calibration_cost") for s in store.namelist()) == 4
    assert reproduce(*args, per_batch=1, verify_only=True) == result
    db = out / "study.sqlite3"
    study = optuna.load_study(study_name="catboost", storage=f"sqlite:///{db.as_posix()}")
    assert [t.user_attrs["batch"] for t in study.trials] == [1, 2]
    with pytest.raises(ValueError, match="Incompatible"):
        tune(raw.head(280), config, db, {"seed": 999}, 2, 1)
    (out / "locked_params.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash mismatch"):
        reproduce(*args, per_batch=1, verify_only=True)


def test_ranking_excludes_promising_partial_results_and_recomputes_costs(tmp_path):
    db = tmp_path / "trials.sqlite3"
    uri = f"sqlite:///{db.as_posix()}"
    contract = {"per_batch": 2, "folds": [{"threshold_end": 5, "end": 10}] * 3}
    for i, name in enumerate(MODELS):
        study = optuna.create_study(storage=uri, study_name=name)
        study.set_user_attr("contract", contract)
        loss = 20 - i
        attrs = {f"fold_{j}": {"cost": loss, "rows": 5} for j in range(3)}
        study.add_trial(optuna.trial.create_trial(value=loss / 5, user_attrs=attrs))
        if name != "B2":
            study.add_trial(
                optuna.trial.create_trial(
                    state=optuna.trial.TrialState.PRUNED, value=0.0, intermediate_values={0: 0.0}
                )
            )
    lock, _ = select_models(db, contract, load_config(), 1)
    assert lock["winner"] == "catboost"
    assert lock["candidates"]["catboost"]["trial"] == 0
    assert lock["candidates"]["amount"]["pruned"] == 1
    assert lock["candidates"]["amount"]["sample_weight"] == "TransactionAmt"
    assert lock["candidates"]["lightgbm"]["sample_weight"] is None
