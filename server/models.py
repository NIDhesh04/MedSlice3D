from __future__ import annotations

from typing import List, Literal
from pydantic import BaseModel, Field


class WindowLevelPreset(BaseModel):
    name: str
    ww: float
    wl: float


class VolumeSummary(BaseModel):
    id: str
    name: str
    modality_hint: Literal["CT", "MRI"]
    dims: List[int]
    spacing_mm: List[float]


class VolumeMetadata(BaseModel):
    id: str
    name: str
    modality_hint: Literal["CT", "MRI"]
    dims: List[int]
    spacing_mm: List[float]
    intensity_range: List[int]
    memory_mb: float
    default_ww: float
    default_wl: float
    default_iso_threshold: int
    presets: List[WindowLevelPreset]


class InferRequest(BaseModel):
    volume_id: str = Field(..., description="Loaded volume identifier")
    plane: Literal["axial", "sagittal", "coronal"] = "axial"
    index: int = Field(..., ge=0)
    precision: Literal["fp32", "int8"] = "fp32"
    threshold: float = Field(0.5, ge=0.05, le=0.95)


class HealthResponse(BaseModel):
    status: str
    threads: int
    volumes_loaded: List[str]
    onnx_models: List[str]
