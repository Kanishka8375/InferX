"""Request/response Pydantic models for the InferX inference server."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    prompt: str = Field(..., description="Input text prompt for generation.")
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=0)
    do_sample: bool = Field(default=True)
    stream: bool = Field(default=False, description="Use streaming endpoint instead.")


class PredictResponse(BaseModel):
    generated_text: str
    prompt_tokens: int
    generated_tokens: int
    latency_ms: float
    model_id: str
    strategy: str


class BatchPredictRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=32)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    do_sample: bool = Field(default=False)


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    batch_size: int
    total_latency_ms: float
    throughput_tokens_per_second: float


class HealthResponse(BaseModel):
    status: str = "ok"
    model_id: str
    strategy: str


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    message: str = ""


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
