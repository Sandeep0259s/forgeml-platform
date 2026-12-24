"""FastAPI serving layer and standardized PredictionEnvelope (completed in Iteration 5)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionEnvelope(BaseModel):
    """Standardized prediction response decoupled from frontend visualization logic."""

    prediction: Any
    probabilities: dict[str, float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str
    task_type: str
    feature_contributions: dict[str, float] | None = None
    heatmap_uri: str | None = None
    citations: list[str] | None = None
