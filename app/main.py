"""Run locally with uvicorn app.main:app --host 127.0.0.1 --port 8000."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter_ns

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError, ResponseError

from app.decision_log import DecisionLog, LogUnavailable, log_record
from app.feature_store import RAW_FIELDS, FeatureStore
from app.schemas import Decision, Transaction
from app.scoring import ROOT, artifact_dir, load_scorer


class ScoreResponse(JSONResponse):
    """State the encoding explicitly for older HTTP clients."""

    def __init__(self, content, status_code: int = 200, **kwargs):
        super().__init__(content, status_code=status_code, **kwargs)
        self.headers["content-type"] = "application/json; charset=utf-8"


def create_app(
    *, directory: Path | None = None, store: FeatureStore | None = None, log_dir: Path | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.scoring_errors = (ValueError, ArithmeticError)
        if demo:
            from app.demo import DemoScorer

            api.state.scorer = DemoScorer()
        else:
            from lightgbm.basic import LightGBMError

            api.state.scoring_errors += (LightGBMError,)
            api.state.scorer = load_scorer(directory or artifact_dir())
        history = (
            store
            if store is not None
            else FeatureStore(namespace="fraud:demo" if demo else "fraud:v1")
        )
        try:
            history.client.ping()
            api.state.store = history
            with DecisionLog(log_dir or ROOT / "artifacts/decision-log") as log:
                api.state.decision_log = log
                yield
        finally:
            if store is None:
                history.client.close()

    demo = os.getenv("FRAUD_DEMO") == "1"
    name = "Synthetic demo" if demo else "M4"
    api = FastAPI(title=f"Fraud Detection · {name}", version="1.2", lifespan=lifespan)

    @api.exception_handler(LogUnavailable)
    async def log_unavailable(request: Request, exc: LogUnavailable):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # Never echo payloads, especially invalid JSON numbers, in validation errors.
        details = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @api.get("/health")
    def health(request: Request):
        """Readiness of the model, decision log and Redis connection."""
        request.app.state.decision_log.check()
        try:
            request.app.state.store.client.ping()
        except RedisError as exc:
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc
        result = {"status": "ok", "policy": "M4", "redis": "ok"}
        if demo:
            result["mode"] = "synthetic"
        return result

    @api.post("/score", response_model=Decision, response_class=ScoreResponse)
    def score(transaction: Transaction, request: Request) -> Decision:
        """Score one transaction and explain the largest positive raw feature contributions."""
        # Pydantic enforces hard input rules before any Redis operation.
        raw = transaction.model_dump(exclude_none=True)
        state = request.app.state
        timings = {}
        with state.decision_log.reserve() as record:
            start = perf_counter_ns()
            history = record_history(state.store, raw, timings)
            timings["feature_store_ms"] = (perf_counter_ns() - start) / 1e6
            try:
                decision = state.scorer.score(raw, history, timings=timings)
            except state.scoring_errors as exc:
                # The Lua write has committed. Never retry or fabricate an approval.
                raise HTTPException(503, "SCORING_FAILED_AFTER_RECORDING") from exc
            record.update(log_record(raw, decision, timings))
            return decision

    def record_history(store, raw, timings):
        try:
            return store.process({name: raw.get(name) for name in RAW_FIELDS}, timings=timings)
        except ResponseError as exc:
            for code in ("DUPLICATE_TRANSACTION", "OUT_OF_ORDER"):
                if code in str(exc):
                    raise HTTPException(409, code) from exc
            if "HISTORY_EXPIRED" in str(exc):
                raise HTTPException(503, "HISTORY_EXPIRED") from exc
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc
        except RedisError as exc:
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc

    return api


app = create_app()
