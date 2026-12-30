"""Pydantic schemas defining the API input/output contracts for JalRakshak AI."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class SampleInput(BaseModel):
    """Physicochemical water measurements (null allowed to exercise missing-value imputation)."""

    ph: Optional[float] = Field(default=None, description="Acidity/alkalinity (0-14 pH units)")
    Hardness: Optional[float] = Field(default=None, description="Capacity to precipitate soap (mg/L as CaCO3)")
    Solids: Optional[float] = Field(default=None, description="Total dissolved solids (ppm / mg/L)")
    Chloramines: Optional[float] = Field(default=None, description="Disinfectant concentration (ppm / mg/L)")
    Sulfate: Optional[float] = Field(default=None, description="Dissolved sulfate (mg/L)")
    Conductivity: Optional[float] = Field(default=None, description="Electrical conductivity (uS/cm)")
    Organic_carbon: Optional[float] = Field(default=None, description="Total organic carbon (ppm / mg/L)")
    Trihalomethanes: Optional[float] = Field(default=None, description="Disinfection byproduct (ug/L)")
    Turbidity: Optional[float] = Field(default=None, description="Light-scattering suspended matter (NTU)")


class AnalyzeRequest(BaseModel):
    sample: SampleInput
    save_to_history: bool = True
    source_tag: str = "water_sample_analyzer"


class WhatIfRequest(BaseModel):
    baseline: SampleInput
    modified: SampleInput
    sweep_feature: Optional[str] = "ph"


class BatchRowsRequest(BaseModel):
    rows: list[dict[str, Any]]


class RegressionSurfaceRequest(BaseModel):
    feature_x: str = "Hardness"
    feature_y: str = "Solids"
    baseline: Optional[SampleInput] = None
    grid_size: int = Field(default=16, ge=8, le=24)
