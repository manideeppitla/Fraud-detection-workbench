from __future__ import annotations

from datetime import datetime
import math
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ReasonItem(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


# Optional original IEEE-CIS columns only. Server-owned timestamps, amounts, IDs,
# labels and all computed features must not be overridden by this field.
_OPTIONAL = re.compile(r"(?:V(?:[1-9]|[1-9][0-9]|[12][0-9]{2}|3[0-3][0-9])|C(?:[1-9]|1[0-4])|D(?:[1-9]|1[0-5])|M[1-9]|id_(?:0[1-9]|[12][0-9]|3[0-8])|card[3-6]|addr2|dist[12]|DeviceType|DeviceInfo)\Z")


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transaction_id: int = Field(..., ge=1, le=2_147_483_647, strict=True)
    transaction_dt: int = Field(..., ge=0, le=10**12, strict=True)
    transaction_amt: float = Field(..., gt=0.0, le=1e9, strict=True)
    product_cd: Optional[str] = Field(default=None, max_length=16)
    card1: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    card2: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    addr1: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    p_emaildomain: Optional[str] = Field(default=None, max_length=128)
    r_emaildomain: Optional[str] = Field(default=None, max_length=128)
    extra_features: dict[str, Any] = Field(default_factory=dict, max_length=415)

    @field_validator("extra_features")
    @classmethod
    def optional_features_are_safe(cls, values: dict[str, Any]) -> dict[str, Any]:
        for key, value in values.items():
            if not _OPTIONAL.fullmatch(key):
                raise ValueError("extra_features must contain only optional IEEE-CIS raw columns")
            if value is None:
                continue
            if type(value) is str:
                if len(value) > 128:
                    raise ValueError("Optional categorical values must be at most 128 characters")
            elif type(value) not in (int, float) or abs(value) > 1e12 or not math.isfinite(value):
                raise ValueError("Optional values must be finite, bounded JSON numbers, short strings or null")
        return values


class ScoreResponse(BaseModel):
    prediction_id: int
    transaction_id: int
    score: float
    threshold_used: float
    is_flagged: bool
    model_version: str
    reasons: list[ReasonItem]


class AlertItem(BaseModel):
    prediction_id: int
    transaction_id: int
    transaction_dt: int
    transaction_amt: float
    card1: Optional[int]
    p_emaildomain: Optional[str]
    score: float
    threshold_used: float
    is_flagged: bool
    model_version: str
    reasons: list[ReasonItem]
    review_status: str
    reviewer: Optional[str]
    notes: Optional[str]
    updated_at: Optional[datetime]


class AlertsResponse(BaseModel):
    count: int
    alerts: list[AlertItem]


class ReviewUpdateRequest(BaseModel):
    status: Literal["confirmed_fraud", "false_alarm", "pending"]
    reviewer: str = Field(..., min_length=1, max_length=64)
    notes: Optional[str] = Field(default=None, max_length=500)

    @field_validator("reviewer")
    @classmethod
    def reviewer_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("reviewer must not be blank")
        return stripped


class ReviewUpdateResponse(BaseModel):
    prediction_id: int
    transaction_id: int
    status: str
    reviewer: str
    notes: Optional[str]
    updated_at: datetime
