"""Cost tuning on strictly chronological partitions of Train."""

from dataclasses import dataclass
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import polars as pl

from fraud_detection.baselines import fit_encoder, lightgbm_device, transform
from fraud_detection.evaluate import total_cost
from fraud_detection.threshold import select_threshold, threshold_curve

FAMILIES = ("lightgbm", "amount", "catboost")
MODELS = ("B2", *FAMILIES)
TRIALS_PER_BATCH = 10  # per family


@dataclass(frozen=True)
class Fold:
    fit_end: int
    threshold_end: int
    end: int


def windows(train: pl.DataFrame) -> list[Fold]:
    """Exclusive ends. Move a nominal boundary left to keep one second intact."""
    times = train["TransactionDT"].to_numpy()
    n = len(times)
    if n < 10 or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected chronological Train")
    cuts = {i: int(np.searchsorted(times, times[n * i // 10])) for i in range(3, 9)}
    cuts[10] = n
    folds = [Fold(cuts[i], cuts[i + 1], cuts[i + 3]) for i in (3, 5, 7)]
    for f in folds:
        if not 0 < f.fit_end < f.threshold_end < f.end:
            raise ValueError("Insufficient distinct seconds for expanding windows")
        for a, b in ((0, f.fit_end), (f.fit_end, f.threshold_end), (f.threshold_end, f.end)):
            if set(train["isFraud"][a:b].unique()) != {0, 1}:
                raise ValueError("Both classes required in every fold partition")
    return folds


def suggest(trial: optuna.Trial, name: str) -> dict:
    params = {
        "iterations": trial.suggest_int("iterations", 60, 140, step=20),
        "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.16, log=True),
    }
    if name == "catboost":
        return {
            **params,
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
        }
    return {
        **params,
        "num_leaves": trial.suggest_int("num_leaves", 16, 64, step=8),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 180, step=20),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.55, 1),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.1, 10, log=True),
    }


def recipe(name: str, params: dict, config: dict) -> dict:
    threads = config["baseline"]["n_jobs"]
    seed = config["seed"]
    gpu = config.get("train_device") == "gpu"
    if name == "catboost":
        return dict(
            **params,
            random_seed=seed,
            thread_count=threads,
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
            border_count=32,
            **({"task_type": "GPU", "devices": "0"} if gpu else {}),
        )
    if name == "B2":
        return dict(
            random_state=seed, n_jobs=threads, verbosity=1 if gpu else -1, **lightgbm_device(config)
        )
    return dict(
        **params,
        objective="binary",
        seed=seed,
        num_threads=threads,
        verbosity=-1,
        force_col_wise=True,
        max_bin=63,
        feature_pre_filter=False,
        **lightgbm_device(config),
    )


class TrainingData:
    """Reuse fit-only bins across trials. Each fold owns its encoder and bin boundaries."""

    def __init__(self, fit: pl.DataFrame, future: pl.DataFrame):
        if fit["TransactionDT"].max() >= future["TransactionDT"].min():
            raise ValueError("Fit must strictly precede scoring")
        self.encoder = fit_encoder(fit)
        self.x = transform(fit, self.encoder)
        self.y = fit["isFraud"].to_numpy()
        self.amount = fit["TransactionAmt"].to_numpy()
        self.future = transform(future, self.encoder)
        self.pool = None
        self.bins = {}

    def fit_predict(self, name: str, params: dict, path: Path | None = None) -> np.ndarray:
        if name == "catboost":
            model = cb.CatBoostClassifier(**params)
            if params.get("task_type") == "GPU":
                # Let the GPU trainer construct its own bins from the fit rows.
                model.fit(self.x, self.y)
            else:
                if self.pool is None:
                    self.pool = cb.Pool(self.x, label=self.y, thread_count=params["thread_count"])
                    self.pool.quantize(
                        border_count=params["border_count"], random_seed=params["random_seed"]
                    )
                model.fit(self.pool)
            if path:
                model.save_model(str(path))
            scores = model.predict_proba(self.future, thread_count=params["thread_count"])[:, 1]
            if params.get("task_type") == "GPU":
                print(
                    f"CatBoost GPU distinct scores={len(np.unique(scores))}, "
                    f"max leaves={model.get_tree_leaf_counts().max()}",
                    flush=True,
                )
            return scores
        if name == "B2":
            model = lgb.LGBMClassifier(**params).fit(self.x, self.y).booster_
            threads = params["n_jobs"]
        else:
            options = params.copy()
            rounds = options.pop("iterations")
            threads = options["num_threads"]
            if name not in self.bins:
                self.bins[name] = lgb.Dataset(
                    self.x,
                    label=self.y,
                    weight=self.amount if name == "amount" else None,
                    params={
                        k: options[k]
                        for k in (
                            "max_bin",
                            "feature_pre_filter",
                            "num_threads",
                            "verbosity",
                            "seed",
                            "device_type",
                            "gpu_device_id",
                            "gpu_platform_id",
                        )
                        if k in options
                    },
                )
            model = lgb.train(options, self.bins[name], num_boost_round=rounds)
        if path:
            model.save_model(str(path))
        return model.predict(self.future, num_threads=threads)


def score_fold(future: pl.DataFrame, scores: np.ndarray, cut: int, cm: dict) -> dict:
    """Tune t on an earlier block, then charge only the later validation rows."""
    y = future["isFraud"].to_numpy()
    amt = future["TransactionAmt"].to_numpy()
    threshold = select_threshold(threshold_curve(y[:cut], scores[:cut], amt[:cut], cm))
    loss = total_cost(y[cut:], scores[cut:] >= threshold, amt[cut:], cm)
    return {"threshold": threshold, "cost": loss, "rows": len(y) - cut}


def tune(
    train: pl.DataFrame,
    config: dict,
    database: Path,
    contract: dict,
    batches: int,
    per_batch: int = TRIALS_PER_BATCH,
) -> None:
    """Resume sequentially, counting only finished or pruned trials toward a batch."""
    if batches < 1 or per_batch < 1:
        raise ValueError("Expected a positive trial budget")
    folds = windows(train)
    cache = {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for batch in range(1, batches + 1):
        storage = optuna.storages.RDBStorage(f"sqlite:///{database.resolve().as_posix()}")
        for i, name in enumerate(MODELS):
            study = optuna.create_study(
                study_name=name,
                storage=storage,
                direction="minimize",
                load_if_exists=True,
                pruner=optuna.pruners.MedianPruner(n_startup_trials=4),
            )
            if not study.trials and not study.user_attrs:
                study.set_user_attr("contract", contract)
            if study.user_attrs.get("contract") != contract:
                raise ValueError("Incompatible study. Use a new report directory.")
            target = 1 if name == "B2" else per_batch * batch
            done = sum(t.state.name in {"COMPLETE", "PRUNED"} for t in study.trials)
            print(f"Batch {batch}/{batches} {name} {done}/{target}", flush=True)
            for _ in range(done, target):
                # A new seeded sampler per trial also reproduces the next draw after restart.
                study.sampler = optuna.samplers.TPESampler(
                    seed=config["seed"] + 10000 * i + len(study.trials), n_startup_trials=5
                )
                trial = study.ask()
                params = recipe(name, {} if name == "B2" else suggest(trial, name), config)
                trial.set_user_attr("batch", batch)
                loss = rows = 0
                for j, f in enumerate(folds):
                    future = train[f.fit_end : f.end]
                    if j not in cache:
                        cache[j] = TrainingData(train[: f.fit_end], future)
                    scores = cache[j].fit_predict(name, params)
                    result = score_fold(
                        future, scores, f.threshold_end - f.fit_end, config["cost_matrix"]
                    )
                    trial.set_user_attr(f"fold_{j}", result)
                    loss += result["cost"]
                    rows += result["rows"]
                    trial.report(loss / rows, step=j)
                    if j + 1 < len(folds) and trial.should_prune():
                        study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                        break
                else:
                    study.tell(trial, loss / rows)
                print(f"{name}/{trial.number} folds={j + 1} cost/row={loss / rows:.6f}", flush=True)
        storage.remove_session()
        storage.engine.dispose()
