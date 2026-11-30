"""Schemas for the batch inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .adapters import ADAPTER_NAME_RE


class BatchItem(BaseModel):
    adapter: str = Field(
        ...,
        description="Name of the LoRA adapter to apply to this row.",
        examples=["finance"],
    )
    features: list[float] = Field(
        ...,
        min_length=1,
        description="Feature vector; length must equal the base model input dim.",
        examples=[[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]],
    )
    external_id: str | None = Field(
        default=None,
        description="Opaque caller-supplied row id, echoed back in the result.",
    )

    @field_validator("adapter")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not ADAPTER_NAME_RE.match(value):
            raise ValueError(
                "adapter must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
            )
        return value


class PredictRequest(BaseModel):
    items: list[BatchItem] = Field(
        ..., min_length=1, max_length=2048, description="Rows in input order."
    )
    return_probabilities: bool = Field(
        default=False, description="Include softmax probabilities per row."
    )
    stream: bool = Field(
        default=False,
        description=(
            "Return an NDJSON stream (media type application/x-ndjson): one "
            "JSON object per line, rows in completion order, a summary line "
            "last. Also enabled via an 'Accept: application/x-ndjson' header."
        ),
    )
    batch_id: str | None = Field(
        default=None, max_length=128, description="Optional caller batch id."
    )


class PredictResult(BaseModel):
    index: int
    external_id: str | None
    adapter: str
    label: int
    label_name: str
    logits: list[float]
    probabilities: list[float] | None = None


class BatchTiming(BaseModel):
    total_ms: float
    residency_wait_ms: float
    compute_ms: float


class PredictResponse(BaseModel):
    batch_id: str | None
    results: list[PredictResult]
    timing: BatchTiming
    residency: dict = Field(
        description="Adapter residency snapshot taken after the batch finished."
    )


class AdapterResidency(BaseModel):
    capacity: int
    occupied: int
    resident_count: int
    loading_count: int
    waiting: dict[str, int] = Field(
        default_factory=dict,
        description="Adapter name -> number of callers waiting for that load.",
    )
    resident: list[dict]
    loading: list[str]
    stats: dict


class ErrorDetail(BaseModel):
    code: str
    message: str
    adapter: str | None = None
    index: int | None = None
    batch_id: str | None = None


# --- NDJSON streaming mode -------------------------------------------------
# One JSON object per line, in this order: zero or more result/error lines
# (in row-completion order), then exactly one summary line.


class StreamResultLine(PredictResult):
    """A finished row; same fields as the JSON-mode ``PredictResult``."""

    type: Literal["result"] = "result"


class StreamErrorBody(BaseModel):
    code: str = Field(description="'adapter_load_failed', 'invalid_features', or 'internal_error'.")
    message: str


class StreamErrorLine(BaseModel):
    """A row that failed; the rest of the batch keeps going."""

    type: Literal["error"] = "error"
    index: int
    external_id: str | None
    adapter: str
    error: StreamErrorBody


class StreamSummaryLine(BaseModel):
    """Final line of every stream: row counts and timing for the whole batch."""

    type: Literal["summary"] = "summary"
    batch_id: str | None
    succeeded: int
    failed: int
    timing: BatchTiming
