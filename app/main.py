"""Run locally with uvicorn app.main:app --host 127.0.0.1 --port 8000."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from lightgbm.basic import LightGBMError
from redis.exceptions import RedisError, ResponseError

from app.feature_store import RAW_FIELDS, FeatureStore
from app.schemas import Decision, Transaction
from app.scoring import artifact_dir, load_scorer


class ScoreResponse(JSONResponse):
    """Windows PowerShell 5.1 needs an explicit charset for Vietnamese reason labels."""

    def __init__(self, content, status_code: int = 200, **kwargs):
        super().__init__(content, status_code=status_code, **kwargs)
        self.headers["content-type"] = "application/json; charset=utf-8"


def create_app(*, directory: Path | None = None, store: FeatureStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        api.state.scorer = load_scorer(directory or artifact_dir())
        history = store if store is not None else FeatureStore()
        try:
            history.client.ping()
            api.state.store = history
            yield
        finally:
            if store is None:
                history.client.close()

    api = FastAPI(title="Fraud Detection · M4", version="1.1", lifespan=lifespan)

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
        """Readiness of the frozen M4 artifacts and Redis connection."""
        try:
            request.app.state.store.client.ping()
        except RedisError as exc:
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc
        return {"status": "ok", "policy": "M4", "redis": "ok"}

    @api.post("/score", response_model=Decision, response_class=ScoreResponse)
    def score(transaction: Transaction, request: Request) -> Decision:
        """Score one transaction and explain the largest positive contributions before Platt."""
        # Pydantic enforces hard input rules before any Redis operation.
        raw = transaction.model_dump(exclude_none=True)
        state = request.app.state
        try:
            history = state.store.process({name: raw.get(name) for name in RAW_FIELDS})
        except ResponseError as exc:
            for code in ("DUPLICATE_TRANSACTION", "OUT_OF_ORDER"):
                if code in str(exc):
                    raise HTTPException(409, code) from exc
            if "HISTORY_EXPIRED" in str(exc):
                raise HTTPException(503, "HISTORY_EXPIRED") from exc
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc
        except RedisError as exc:
            raise HTTPException(503, "REDIS_UNAVAILABLE") from exc

        try:
            return state.scorer.score(raw, history)
        except (LightGBMError, ValueError, ArithmeticError) as exc:
            # The Lua write has committed. Never retry or fabricate an approval.
            raise HTTPException(503, "SCORING_FAILED_AFTER_RECORDING") from exc

    return api


app = create_app()
