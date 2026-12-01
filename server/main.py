from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys
from typing import Dict, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import _medslice_core as core  # noqa: E402
from ai.inference import OnnxSegmentationEngine  # noqa: E402
from server.models import (  # noqa: E402
    HealthResponse,
    InferRequest,
    VolumeMetadata,
    VolumeSummary,
    WindowLevelPreset,
)

PLANE_MAP: Dict[str, core.Plane] = {
    "axial": core.Plane.AXIAL,
    "sagittal": core.Plane.SAGITTAL,
    "coronal": core.Plane.CORONAL,
}

CLINICAL_PRESETS = [
    WindowLevelPreset(name="Lung", ww=1500.0, wl=-600.0),
    WindowLevelPreset(name="Bone", ww=2000.0, wl=300.0),
    WindowLevelPreset(name="Soft Tissue", ww=400.0, wl=40.0),
    WindowLevelPreset(name="Brain", ww=80.0, wl=40.0),
]

EXPOSED_HEADERS = [
    "X-Slice-Width",
    "X-Slice-Height",
    "X-Spacing-X",
    "X-Spacing-Y",
    "X-Compute-Ms",
    "X-Plane",
    "X-Slice-Index",
    "X-Mode",
    "X-Point-Count",
    "X-Mask-Width",
    "X-Mask-Height",
    "X-Infer-Ms",
    "X-Confidence",
    "X-Max-Prob",
    "X-Coverage-Pct",
    "X-Foreground-Pixels",
    "X-Precision",
]


class AppState:
    def __init__(self) -> None:
        self.volumes: Dict[str, core.Volume3D] = {}
        self.labels: Dict[str, str] = {}
        self.ai_engine: OnnxSegmentationEngine | None = None


state = AppState()


def _data_dir() -> Path:
    return Path(os.environ.get("MEDSLICE_DATA_DIR", str(REPO_ROOT / "data")))


def _models_dir() -> Path:
    return Path(os.environ.get("MEDSLICE_MODELS_DIR", str(REPO_ROOT / "ai" / "models")))


def _compute_mri_presets(vol: core.Volume3D) -> list[WindowLevelPreset]:
    span = max(1, int(vol.max_val - vol.min_val))
    mid = 0.5 * float(vol.max_val + vol.min_val)

    nz = max(1, vol.nz)
    sample_indices = np.linspace(0, nz - 1, num=min(12, nz), dtype=int).tolist()
    fg_chunks = []
    for idx in sample_indices:
        arr = core.ComputeEngine.extract_raw_slice(vol, core.Plane.AXIAL, int(idx)).to_numpy()
        fg = arr[arr > vol.min_val]
        if fg.size > 0:
            fg_chunks.append(fg)

    if fg_chunks:
        fg_all = np.concatenate(fg_chunks)
        p2, p5, p50, p95, p99 = np.percentile(fg_all, [2.0, 5.0, 50.0, 95.0, 99.0])
    else:
        p2 = float(vol.min_val)
        p5 = p2 + 0.05 * span
        p50 = mid
        p95 = p2 + 0.95 * span
        p99 = float(vol.max_val)

    def from_bounds(name: str, lo: float, hi: float) -> WindowLevelPreset:
        ww = float(max(10, round(hi - lo)))
        wl = float(round(0.5 * (hi + lo)))
        return WindowLevelPreset(name=name, ww=ww, wl=wl)

    return [
        from_bounds("Brain (MRI)", p2, p99),
        from_bounds("Cortex", p5, p95),
        from_bounds("+Gd Bright", p50, float(vol.max_val)),
        WindowLevelPreset(name="Full", ww=float(span), wl=float(round(mid))),
    ]


def _build_metadata(vol_id: str, vol: core.Volume3D) -> VolumeMetadata:
    is_ct = bool(vol.is_ct_likely)
    modality: Literal["CT", "MRI"] = "CT" if is_ct else "MRI"
    span = max(1, int(vol.max_val - vol.min_val))
    mid = 0.5 * float(vol.max_val + vol.min_val)
    default_iso = 250 if is_ct else int(vol.min_val + 0.35 * span)

    if is_ct:
        presets = list(CLINICAL_PRESETS)
        presets.append(WindowLevelPreset(name="Auto", ww=float(span), wl=mid))
        default_ww = 400.0
        default_wl = 40.0
    else:
        presets = _compute_mri_presets(vol)
        default_ww = presets[0].ww
        default_wl = presets[0].wl

    return VolumeMetadata(
        id=vol_id,
        name=state.labels.get(vol_id, vol_id),
        modality_hint=modality,
        dims=list(vol.dims),
        spacing_mm=[round(float(x), 4) for x in vol.spacing_mm],
        intensity_range=[int(vol.min_val), int(vol.max_val)],
        memory_mb=round(float(vol.memory_bytes) / (1024.0 * 1024.0), 2),
        default_ww=default_ww,
        default_wl=default_wl,
        default_iso_threshold=default_iso,
        presets=presets,
    )


def _get_volume(vol_id: str) -> core.Volume3D:
    if vol_id not in state.volumes:
        raise HTTPException(status_code=404, detail=f"Unknown volume id '{vol_id}'")
    return state.volumes[vol_id]


def _plane_depth(vol: core.Volume3D, plane: str) -> int:
    if plane == "axial":
        return vol.nz
    if plane == "sagittal":
        return vol.nx
    if plane == "coronal":
        return vol.ny
    raise HTTPException(status_code=400, detail=f"Invalid plane '{plane}'")


@asynccontextmanager
async def lifespan(_: FastAPI):
    loader = core.NiftiLoader()
    data_dir = _data_dir()
    candidates = [
        ("ct_abdo", "CT Thorax/Abdomen (CT_Abdo.nii.gz)", data_dir / "CT_Abdo.nii.gz"),
        ("mr_gd", "Brain MRI +Gd (MR_Gd.nii.gz)", data_dir / "MR_Gd.nii.gz"),
    ]
    state.volumes.clear()
    state.labels.clear()
    for vol_id, label, path in candidates:
        if path.exists():
            state.volumes[vol_id] = loader.load(str(path))
            state.labels[vol_id] = label

    models_dir = _models_dir()
    low_memory = os.environ.get("MEDSLICE_LOW_MEMORY", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    ort_threads = int(os.environ.get("MEDSLICE_ORT_THREADS", "2" if low_memory else "4"))
    state.ai_engine = OnnxSegmentationEngine(
        models_dir=models_dir,
        intra_threads=ort_threads,
        single_session_mode=low_memory,
    )
    if not low_memory:
        # Warm up available ONNX models at startup so first UI request has zero session-init spike
        for prec in ("fp32", "int8"):
            if state.ai_engine.model_paths[prec].exists():
                state.ai_engine.get_session(prec)
    yield
    state.volumes.clear()


app = FastAPI(
    title="MedSlice3D Compute & Inference API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=EXPOSED_HEADERS,
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    available_models = []
    if state.ai_engine is not None:
        for prec, path in state.ai_engine.model_paths.items():
            if path.exists():
                available_models.append(prec)
    return HealthResponse(
        status="ok",
        threads=int(core.ComputeEngine.max_threads()),
        volumes_loaded=list(state.volumes.keys()),
        onnx_models=available_models,
    )


@app.get("/api/volumes", response_model=list[VolumeSummary])
def list_volumes() -> list[VolumeSummary]:
    items = []
    for vol_id, vol in state.volumes.items():
        items.append(
            VolumeSummary(
                id=vol_id,
                name=state.labels.get(vol_id, vol_id),
                modality_hint="CT" if vol.is_ct_likely else "MRI",
                dims=list(vol.dims),
                spacing_mm=[round(float(x), 4) for x in vol.spacing_mm],
            )
        )
    return items


@app.get("/api/volume", response_model=VolumeMetadata)
def get_volume(id: str = Query("ct_abdo")) -> VolumeMetadata:
    vol = _get_volume(id)
    return _build_metadata(id, vol)


@app.get("/api/slice")
def get_slice(
    id: str = Query("ct_abdo"),
    plane: Literal["axial", "sagittal", "coronal"] = Query("axial"),
    index: int = Query(0, ge=0),
    ww: float = Query(400.0, gt=0.0),
    wl: float = Query(40.0),
    mip: bool = Query(False),
    slab: int = Query(10, ge=1, le=128),
) -> Response:
    vol = _get_volume(id)
    depth = _plane_depth(vol, plane)
    clamped_idx = max(0, min(index, depth - 1))
    cpp_plane = PLANE_MAP[plane]

    if mip:
        result = core.ComputeEngine.compute_mip(vol, cpp_plane, clamped_idx, slab, ww, wl, 0)
        mode = f"MIP-{slab}"
    else:
        result = core.ComputeEngine.extract_slice(vol, cpp_plane, clamped_idx, ww, wl, 0)
        mode = "MPR"

    headers = {
        "X-Slice-Width": str(result.width),
        "X-Slice-Height": str(result.height),
        "X-Spacing-X": f"{result.spacing_x:.6f}",
        "X-Spacing-Y": f"{result.spacing_y:.6f}",
        "X-Compute-Ms": f"{result.compute_ms:.4f}",
        "X-Plane": plane,
        "X-Slice-Index": str(clamped_idx),
        "X-Mode": mode,
        "Cache-Control": "no-store",
    }
    return Response(
        content=result.pixels_bytes(),
        media_type="application/octet-stream",
        headers=headers,
    )


@app.get("/api/isosurface")
def get_isosurface(
    id: str = Query("ct_abdo"),
    threshold: int = Query(250),
    stride: int = Query(2, ge=1, le=8),
    max_points: int = Query(60000, ge=100, le=200000),
) -> Response:
    vol = _get_volume(id)
    iso = core.ComputeEngine.extract_isosurface_points(vol, threshold, stride, max_points, 0)
    headers = {
        "X-Point-Count": str(iso.point_count),
        "X-Compute-Ms": f"{iso.compute_ms:.4f}",
        "Cache-Control": "no-store",
    }
    return Response(
        content=iso.points_bytes(),
        media_type="application/octet-stream",
        headers=headers,
    )


@app.post("/api/infer")
def infer_slice(req: InferRequest) -> Response:
    if state.ai_engine is None:
        raise HTTPException(status_code=503, detail="ONNX inference engine not initialized")
    vol = _get_volume(req.volume_id)
    depth = _plane_depth(vol, req.plane)
    center = max(0, min(req.index, depth - 1))
    cpp_plane = PLANE_MAP[req.plane]

    s_prev = core.ComputeEngine.extract_raw_slice(vol, cpp_plane, max(0, center - 1)).to_numpy()
    s_curr = core.ComputeEngine.extract_raw_slice(vol, cpp_plane, center).to_numpy()
    s_next = core.ComputeEngine.extract_raw_slice(
        vol, cpp_plane, min(depth - 1, center + 1)
    ).to_numpy()

    res = state.ai_engine.segment_slice(
        [s_prev, s_curr, s_next],
        precision=req.precision,
        threshold=req.threshold,
    )

    headers = {
        "X-Mask-Width": str(res.width),
        "X-Mask-Height": str(res.height),
        "X-Infer-Ms": f"{res.infer_ms:.4f}",
        "X-Confidence": f"{res.confidence:.4f}",
        "X-Max-Prob": f"{res.max_prob:.4f}",
        "X-Coverage-Pct": f"{res.coverage_pct:.4f}",
        "X-Foreground-Pixels": str(res.foreground_pixels),
        "X-Precision": res.precision,
        "Cache-Control": "no-store",
    }
    return Response(
        content=res.mask_bytes,
        media_type="application/octet-stream",
        headers=headers,
    )
