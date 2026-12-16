"""Raw IEEE-CIS inputs and the public M4 decision contract."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator

from fraud_detection.ingest import TEXT_FIELDS
from fraud_detection.uid import UID_FIELDS

# Build the OpenAPI contract without needing any private Kaggle files at import time.
MODEL_FIELDS = (
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    *(f"card{i}" for i in range(1, 7)),
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    *(
        f"{group}{i}"
        for group, size in (("C", 14), ("D", 15), ("M", 9), ("V", 339))
        for i in range(1, size + 1)
    ),
    *(f"id_{i:02d}" for i in range(1, 39)),
    "DeviceType",
    "DeviceInfo",
)
FLOAT_MAX = float(np.finfo(np.float32).max)
Numeric = Annotated[float, Field(ge=-FLOAT_MAX, le=FLOAT_MAX)]


class _TransactionCore(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "TransactionID": 1,
                    "TransactionDT": 86400,
                    "TransactionAmt": 125.50,
                    "ProductCD": "W",
                    "card1": 1200,
                    "addr1": 100,
                    "D1": 1,
                    "DeviceInfo": "demo",
                }
            ]
        },
    )

    TransactionID: int = Field(ge=0, le=2**63 - 1)
    TransactionDT: int = Field(ge=0, le=2**53 - 1, description="Seconds on the IEEE-CIS clock")
    TransactionAmt: float = Field(ge=0, le=FLOAT_MAX, description="Amount in USD")

    @field_validator("TransactionAmt")
    @classmethod
    def amount_as_stored(cls, value: float) -> float:
        # The Day 1 Parquet stores amounts as Float32. Use that same amount everywhere.
        amount = float(np.float32(value))
        if value > 0 and amount == 0:
            raise ValueError("Amount is too small for Float32")
        return amount

    @field_validator(*UID_FIELDS, check_fields=False)
    @classmethod
    def valid_uid_part(cls, value: float | None) -> float | None:
        if value is not None and (
            not value.is_integer()
            or not -(2**63) <= value < 2**63
            or np.float32(value).item() != value
        ):
            raise ValueError("UID components must be whole numbers representable in Float32")
        return value


Transaction = create_model(
    "Transaction",
    __base__=_TransactionCore,
    **{
        name: (str | None if name in TEXT_FIELDS else Numeric | None, None)
        for name in MODEL_FIELDS
        if name not in _TransactionCore.model_fields
    },
)


class History(BaseModel):
    is_missing_uid: bool
    is_new_uid: bool | None
    uid_txn_count_1h: int | None


class Costs(BaseModel):
    APPROVE: float
    STEP_UP: float
    BLOCK: float


class Reason(BaseModel):
    feature: str
    code: str
    label: str
    contribution: float = Field(gt=0, allow_inf_nan=False)


class Explanation(BaseModel):
    """Contributions to the raw log-odds before probability calibration."""

    raw_score: float = Field(allow_inf_nan=False)
    base_value: float = Field(allow_inf_nan=False)
    other_contribution: float = Field(
        allow_inf_nan=False, description="Signed sum of contributions outside the top reasons."
    )
    reasons: list[Reason] = Field(
        max_length=3,
        description="Up to three features that increased the raw score, largest first.",
    )


class Decision(BaseModel):
    TransactionID: int
    policy: Literal["M4"] = "M4"
    raw_probability: float = Field(ge=0, le=1)
    fraud_probability: float = Field(ge=0, le=1)
    action: Literal["APPROVE", "STEP_UP", "BLOCK"]
    expected_costs_usd: Costs
    history: History
    explanation: Explanation
