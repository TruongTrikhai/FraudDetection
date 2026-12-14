"""Run or verify Day 9 tuning and the locked Calibration comparison."""

import argparse
import json
import math
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost as cb
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import polars as pl

from fraud_detection.baselines import PREDICTION_KEYS, read_slice
from fraud_detection.config import load_config
from fraud_detection.day02 import ensure_merged, ensure_split, sha256
from fraud_detection.evaluate import evaluate
from fraud_detection.split import KEYS
from fraud_detection.threshold import select_threshold, threshold_curve
from fraud_detection.tuning import MODELS, TRIALS_PER_BATCH, TrainingData, recipe, tune, windows
from fraud_detection.verification import compare_metrics


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj: dict) -> None:
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def select_models(database: Path, contract: dict, config: dict, batches: int) -> tuple[dict, dict]:
    """Rebuild the ranking from the three out-of-time losses of every complete trial."""
    storage = optuna.storages.RDBStorage(f"sqlite:///{database.resolve().as_posix()}")
    records = {}
    candidates = {}
    try:
        for name in MODELS:
            study = optuna.load_study(study_name=name, storage=storage)
            if study.user_attrs["contract"] != contract:
                raise ValueError("Study inputs differ")
            trials = [t for t in study.trials if t.state.name in {"COMPLETE", "PRUNED"}]
            if len(trials) != (1 if name == "B2" else batches * contract["per_batch"]):
                raise ValueError("Unexpected trial budget")
            records[name] = trials
            complete = [t for t in trials if t.state.name == "COMPLETE"]
            for trial in complete:
                costs = rows = 0
                for j, fold in enumerate(contract["folds"]):
                    result = trial.user_attrs[f"fold_{j}"]
                    if result["rows"] != fold["end"] - fold["threshold_end"]:
                        raise ValueError("Wrong validation rows")
                    costs += result["cost"]
                    rows += result["rows"]
                if not math.isclose(costs / rows, trial.value, rel_tol=1e-12):
                    raise ValueError("CV costs do not match study")
            best = min(complete, key=lambda t: t.value)
            candidates[name] = {
                "trial": best.number,
                "complete": len(complete),
                "pruned": len(trials) - len(complete),
                "cost_per_row": best.value,
                "folds": [best.user_attrs[f"fold_{j}"] for j in range(len(contract["folds"]))],
                "params": recipe(name, best.params, config),
                "sample_weight": "TransactionAmt" if name == "amount" else None,
            }
    finally:
        storage.remove_session()
        storage.engine.dispose()
    winner = min(candidates, key=lambda k: candidates[k]["cost_per_row"])
    return {
        "selection_split": "train",
        "winner": winner,
        "candidates": candidates,
        "contract": contract,
        "batches": batches,
    }, records


def track(out: Path, records: dict, metrics: dict, lock: dict, config: dict) -> int:
    """Export a fresh local MLflow store from SQLite, also after a resumed run."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "mlruns"
        client = mlflow.MlflowClient(tracking_uri=root.resolve().as_uri())
        exp = client.create_experiment("day09")
        for name, trials in records.items():
            for trial in trials:
                run_id = client.create_run(
                    exp,
                    run_name=f"{name}-{trial.number}",
                    tags={
                        "model": name,
                        "state": trial.state.name,
                        "batch": str(trial.user_attrs["batch"]),
                    },
                ).info.run_id
                for key, value in recipe(name, trial.params, config).items():
                    client.log_param(run_id, key, value)
                client.log_param(run_id, "sample_weight", lock["candidates"][name]["sample_weight"])
                for j, value in trial.intermediate_values.items():
                    fold = trial.user_attrs[f"fold_{j}"]
                    client.log_metric(run_id, "running_cost_per_row", value, step=j)
                    for key in ("cost", "threshold"):
                        client.log_metric(run_id, key, fold[key], step=j)
                if trial.state.name == "COMPLETE":
                    client.log_metric(run_id, "cv_cost_per_row", trial.value)
                if trial.number == lock["candidates"][name]["trial"]:
                    client.set_tag(run_id, "winner", str(name == lock["winner"]))
                    for key in ("pr_auc", "brier", "recall_at_fpr", "threshold"):
                        client.log_metric(run_id, f"calibration_{key}", metrics[name][key])
                    client.log_metric(run_id, "calibration_cost", metrics[name]["cost"]["total"])
                client.set_terminated(run_id)
        runs = client.search_runs([exp])
        if len(runs) != sum(map(len, records.values())) or any(
            r.info.status != "FINISHED" for r in runs
        ):
            raise ValueError("MLflow log incomplete")
        shutil.make_archive(str(out / "mlruns"), "zip", tmp, "mlruns")
        return len(runs)


def replay(name: str, path: Path, x: np.ndarray, threads: int) -> np.ndarray:
    if name == "catboost":
        model = cb.CatBoostClassifier()
        model.load_model(str(path))
        return model.predict_proba(x, thread_count=threads)[:, 1]
    return lgb.Booster(model_file=str(path)).predict(x, num_threads=threads)


def reproduce(
    config: dict,
    data_dir: Path,
    input_dir: Path,
    report_dir: Path,
    *,
    batches: int = 2,
    per_batch: int = TRIALS_PER_BATCH,
    verify_only: bool = False,
) -> dict:
    out = report_dir
    split = data_dir / "split_index.parquet"
    db = out / "study.sqlite3"
    lock_path = out / "locked_params.json"
    encoder = out / "encoder.json"
    pred = out / "calibration_predictions.parquet"
    summary = out / "metrics.json"
    models = {
        name: out / "models" / ("catboost.cbm" if name == "catboost" else f"{name}.txt")
        for name in MODELS
    }
    paths = [db, lock_path, encoder, pred, out / "mlruns.zip", *models.values()]
    if verify_only:
        for path in (data_dir / "merged.parquet", split, summary, *paths):
            if not path.is_file():
                raise FileNotFoundError(path)
        saved = _read(summary)
        for path in paths:
            file = path.relative_to(out).as_posix()
            if sha256(path) != saved["sha256"].get(file):
                raise ValueError(f"Hash mismatch for {file}")
        # Reconstruct the original training recipe even on a CPU-only verification host.
        config = {**config, "train_device": _read(lock_path)["contract"].get("train_device", "cpu")}
    merged = ensure_merged(config, data_dir, input_dir)
    index = ensure_split(config, pl.read_parquet(merged, columns=KEYS), data_dir)
    train = read_slice(merged, index, "train")
    contract = {
        **({"train_device": "gpu"} if config.get("train_device") == "gpu" else {}),
        "seed": config["seed"],
        "n_jobs": config["baseline"]["n_jobs"],
        "cost_matrix": config["cost_matrix"],
        "merged_sha256": config["merged_sha256"],
        "index_sha256": sha256(split),
        "folds": [asdict(f) for f in windows(train)],
        "per_batch": per_batch,
        "lightgbm": lgb.__version__,
        "catboost": cb.__version__,
        "optuna": optuna.__version__,
        "search_version": 2 if config.get("train_device") == "gpu" else 1,
    }
    if not verify_only:
        print("Training device", config.get("train_device", "cpu"), flush=True)
        (out / "models").mkdir(parents=True, exist_ok=True)
        tune(train, config, db, contract, batches, per_batch)
    elif (
        config.get("train_device") == "gpu" and _read(lock_path)["contract"]["search_version"] == 1
    ):
        # Old GPU studies are replayable but cannot be extended with the new recipe.
        contract["search_version"] = 1
    lock, records = select_models(db, contract, config, batches)
    if verify_only:
        if lock != _read(lock_path):
            raise ValueError("Model lock differs from study")
    else:
        _write(lock_path, lock)
    cal = read_slice(merged, index, "calibration")
    data = TrainingData(train, cal)
    predictions = cal.select(PREDICTION_KEYS)
    if verify_only:
        saved_pred = pl.read_parquet(pred)
        if data.encoder != _read(encoder) or not predictions.equals(
            saved_pred.select(PREDICTION_KEYS)
        ):
            raise ValueError("Training vocabulary or Calibration rows changed")
    else:
        _write(encoder, data.encoder)
    y = cal["isFraud"].to_numpy()
    amounts = cal["TransactionAmt"].to_numpy()
    cm = config["cost_matrix"]
    metrics = {}
    for name, choice in lock["candidates"].items():
        path = models[name]
        if verify_only:
            scores = saved_pred[name].to_numpy()
            actual = replay(name, path, data.future, contract["n_jobs"])
            np.testing.assert_allclose(actual, scores, rtol=1e-12, atol=1e-12)
            cutoff = saved["metrics"][name]["threshold"]
            np.testing.assert_array_equal(actual >= cutoff, scores >= cutoff)
        else:
            print("Final fit", name, choice["params"], flush=True)
            scores = data.fit_predict(name, choice["params"], path)
            predictions = predictions.with_columns(pl.Series(name, scores))
        t = select_threshold(threshold_curve(y, scores, amounts, cm))
        metrics[name] = evaluate(
            y, scores, amounts, cm, threshold=t, max_fpr=config["baseline"]["max_fpr"]
        )
    if not verify_only:
        predictions.write_parquet(pred, compression="zstd")
        track(out, records, metrics, lock, config)
    result = {
        "winner": lock["winner"],
        "evaluation_split": "calibration",
        "train_rows": len(train),
        "calibration_rows": len(cal),
        "calibration_frauds": int(y.sum()),
        "feature_count": len(data.encoder["columns"]),
        "metrics": metrics,
        "mlflow_runs": sum(map(len, records.values())),
        "mlflow": mlflow.__version__,
        "sha256": {p.relative_to(out).as_posix(): sha256(p) for p in paths},
    }
    if verify_only:
        compare_metrics(result, saved)
    else:
        _write(summary, result)
        (out / "README.md").write_text(render_report(result, lock), encoding="utf-8", newline="\n")
    return result


def render_report(result: dict, lock: dict) -> str:
    winner = result["winner"]
    lines = [
        "# Ngày 9 · So sánh mô hình",
        "",
        f"Thiết bị huấn luyện **{lock['contract'].get('train_device', 'cpu').upper()}**.",
        "",
        f"**Chọn {winner}** theo chi phí trung bình thấp nhất khi kiểm định theo thời gian "
        f"trên {result['train_rows']:,} giao dịch Train. Dùng {result['feature_count']} cột gốc. "
        "Mỗi lượt chọn ngưỡng trên khối đứng trước khối đánh giá. Test chưa chấm điểm.",
        "",
        "## Phần 1 · Ba khối thời gian trong Train",
        "",
        "| Lượt | Huấn luyện | Chọn ngưỡng | Đánh giá |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, f in enumerate(lock["contract"]["folds"], 1):
        a, b, c = f["fit_end"], f["threshold_end"], f["end"]
        lines.append(f"| {i} | {a:,} | {b - a:,} | {c - b:,} |")
    lines += [
        "",
        "## Phần 2 · Chọn cấu hình bằng Optuna",
        "",
        "| Tên | Hoàn tất | Dừng sớm | Trial chọn | "
        "Lượt 1 USD | Lượt 2 USD | Lượt 3 USD | USD/giao dịch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, c in lock["candidates"].items():
        costs = " | ".join(f"{f['cost']:,.2f}" for f in c["folds"])
        lines.append(
            f"| {name} | {c['complete']} | {c['pruned']} | {c['trial']} | "
            f"{costs} | {c['cost_per_row']:.6f} |"
        )
    lines += [
        "",
        f"B2 là mốc cố định. Biến thể amount dùng trọng số bằng TransactionAmt khi huấn luyện. "
        f"Có {result['mlflow_runs']} bản ghi MLflow, gồm cả B2. Xem study.sqlite3 và mlruns.zip.",
        "",
        "## Phần 3 · Đối chiếu trên Calibration",
        "",
        f"Có {result['calibration_rows']:,} giao dịch, "
        f"gồm {result['calibration_frauds']:,} ca gian lận. "
        "Từng ngưỡng được chọn và đo trên cùng Calibration nên chi phí có thể lạc quan. "
        "Bảng này không thay đổi lựa chọn theo Train.",
        "",
        "| Tên | PR-AUC | Brier | Recall khi FPR ≤ 1% | Ngưỡng | FP | FN | Chi phí USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in result["metrics"].items():
        lines.append(
            f"| {name} | {m['pr_auc']:.6f} | {m['brier']:.6f} | "
            f"{m['recall_at_fpr']:.2%} | {m['threshold']:.8f} | "
            f"{m['fp']:,} | {m['fn']:,} | {m['cost']['total']:,.2f} |"
        )
    lines += [
        "",
        "## Phần 4 · Tham số khóa cho Ngày 10",
        "",
        "Lấy xác suất thô ở cột đã chọn trong calibration_predictions.parquet. "
        "Xem locked_params.json để tra toàn bộ cấu hình và encoder.json để tra thứ tự cột.",
        "",
        "~~~json",
        json.dumps(lock["candidates"][winner]["params"], indent=2),
        "~~~",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    device = os.environ.get("FRAUD_TRAIN_DEVICE", "gpu")
    config["train_device"] = device
    if args.report_dir is None:
        args.report_dir = Path("artifacts/day-09-gpu" if device == "gpu" else "artifacts/day-09")
    result = reproduce(
        config,
        args.data_dir,
        args.input_dir,
        args.report_dir,
        batches=args.batches,
        verify_only=args.verify_only,
    )
    print(render_report(result, _read(args.report_dir / "locked_params.json")))


if __name__ == "__main__":
    main()
