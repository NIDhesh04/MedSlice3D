# MedSlice3D

A thin-client, multi-threaded **C++17 / OpenMP** medical imaging compute engine exposed via **`pybind11` + FastAPI**, paired with an **ONNX Runtime (FP32 / INT8)** 2D segmentation stage and a **React / TypeScript / Three.js** clinical quad-viewport workstation packaged in Linux Docker.

---

## Architecture

```mermaid
flowchart LR
    subgraph Client ["Clinical Workstation UI (React + TypeScript + Vite + Three.js)"]
        UI["2x2 Quad-Viewport (Axial / Sagittal / Coronal / 3D WebGL)\nHU Presets, Synced Crosshairs, mm Ruler, AI Overlay"]
    end

    subgraph Proxy ["Nginx Reverse Proxy (:8088)"]
        NGX["Static Bundle + Unbuffered /api/ Binary Streaming"]
    end

    subgraph Backend ["FastAPI + pybind11 + ONNX Runtime (:8000)"]
        API["FastAPI Binary Endpoints\n/api/volume, /api/slice, /api/isosurface, /api/infer"]
        PYB["pybind11 (_medslice_core)\nGIL-Released Raw Uint8Array / Float32Array"]
        CPP["C++17 + OpenMP ComputeEngine\nNiftiLoader (zlib), HU WL, MPR, MIP, Isosurface"]
        ORT["ONNX Runtime CPU EP\nPretrained U-Net (FP32 & Dynamic INT8)"]
    end

    subgraph Data ["Public Clinical Volumes (data/)"]
        NII["CT_Abdo.nii.gz (CT Abdomen)\nMR_Gd.nii.gz (Contrast Brain MRI)"]
    end

    UI <--> NGX
    NGX -- "GET /api/slice (octet-stream + X-* headers)" --> API
    NGX -- "POST /api/infer (octet-stream mask + X-* headers)" --> API
    API --> PYB --> CPP
    API --> ORT
    CPP --> NII
```

### Core Components
1. **C++17 Compute Core ([engine/](engine/)):**
   - RAII move-only [`Volume3D`](engine/include/medslice/volume.hpp) owning contiguous `std::vector<int16_t>` storage, voxel `dims`, and `spacing_mm`.
   - [`IVolumeLoader`](engine/include/medslice/volume_loader.hpp) interface with pure C++17 [`NiftiLoader`](engine/src/nifti_loader.cpp) (`zlib` `.nii` / `.nii.gz` parser supporting endianness detection, `scl_slope`/`scl_inter`, and standard scalar datatypes) and a clean `DicomLoader` stub.
   - Multi-threaded OpenMP [`ComputeEngine`](engine/src/compute_engine.cpp) (`-O3 -fopenmp`, `std::chrono::steady_clock` instrumentation) for HU Window/Leveling, Axial/Sagittal/Coronal MPR slicing, MIP slab projection, and 3D boundary isosurface point extraction.
2. **`pybind11` Bridge & FastAPI Binary Server ([server/](server/)):**
   - [`pybind_module.cpp`](engine/src/pybind_module.cpp) releases the Python GIL during C++ compute and streams raw `application/octet-stream` buffers (`Uint8Array` slices/masks, `Float32Array` 3D points) with dimensions, spacing, and `X-Compute-Ms` / `X-Infer-Ms` headers (zero base64 JSON encoding).
3. **ONNX Runtime AI Stage ([ai/](ai/)):**
   - Pretrained `mateuszbuda/brain-segmentation-pytorch` U-Net (`256x256`, 3-channel adjacent-slice stack) exported to ONNX FP32 and dynamically quantized (`QUInt8`) to INT8 via `onnxruntime.quantization`.
4. **Clinical Quad-Viewport UI ([web/](web/)):**
   - OHIF / 3D Slicer-inspired dark slate workstation (`#000000` viewports, `1px` borders, monospace telemetry) featuring real-time WW/WL clinical presets (*Lung*, *Bone*, *Soft Tissue*, *Brain*), MPR/MIP slab mode, synced 3D crosshairs, physical millimeter (`mm`) ruler, Three.js interactive 3D intersecting slice planes + thresholded isosurface point cloud, and toggleable FP32/INT8 AI overlay.

---

## Real Benchmarks (Linux Docker)

All measurements below were executed inside Linux Docker on real open-source `.nii.gz` clinical scans (`CT_Abdo.nii.gz` and `MR_Gd.nii.gz`) on an **AMD Ryzen 7 8845HS** (16 logical threads).

### 1. C++17 / OpenMP Compute Scaling ([cpp_benchmarks.md](benchmarks/cpp_benchmarks.md))

**Volume:** `CT_Abdo.nii.gz` (`255 x 178 x 256`, `22.16 MB` in `int16_t`, spacing `1.494 x 1.490 x 1.494 mm`, `zlib` load `294.23 ms`, Peak RSS `48.50 MB`)

| Threads | Full-Vol WL (ms) | Speedup | Full Axial MPR (ms) | Full Sagittal MPR (ms) | Speedup (Sag) | Full Coronal MPR (ms) | 24-Slice MIP (ms) | Single Axial Slice (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.54 | 1.00x | 38.85 | 79.14 | 1.00x | 22.01 | 1.337 | 0.080 |
| 2 | 7.26 | 2.00x | 16.41 | 32.66 | 2.42x | 13.12 | 1.300 | 0.072 |
| 4 | 4.21 | 3.45x | 8.32 | 53.54 | 1.48x | 10.00 | 0.762 | 0.045 |
| 8 | 3.99 | 3.65x | 9.14 | 24.65 | 3.21x | 5.88 | 0.350 | 0.035 |
| 16 | 2.36 | 6.16x | 4.04 | 16.91 | 4.68x | 5.03 | 0.399 | 0.142 |

**Volume:** `MR_Gd.nii.gz` (`176 x 188 x 144`, `9.09 MB` in `int16_t`, spacing `0.977 x 0.977 x 1.003 mm`, `zlib` load `46.15 ms`, Peak RSS `48.50 MB`)

| Threads | Full-Vol WL (ms) | Speedup | Full Axial MPR (ms) | Full Sagittal MPR (ms) | Speedup (Sag) | Full Coronal MPR (ms) | 24-Slice MIP (ms) | Single Axial Slice (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.41 | 1.00x | 10.02 | 13.34 | 1.00x | 7.63 | 0.993 | 0.062 |
| 2 | 2.22 | 1.98x | 4.47 | 6.38 | 2.09x | 3.71 | 0.466 | 0.030 |
| 4 | 1.20 | 3.66x | 2.40 | 3.28 | 4.07x | 2.67 | 0.465 | 0.028 |
| 8 | 1.23 | 3.58x | 2.32 | 2.93 | 4.56x | 1.98 | 0.281 | 0.016 |
| 16 | 1.05 | 4.22x | 3.04 | 2.45 | 5.45x | 1.95 | 0.391 | 0.123 |

### 2. ONNX Runtime Inference: FP32 vs. Dynamic INT8 ([onnx_benchmarks.md](benchmarks/onnx_benchmarks.md))

**Model:** `mateuszbuda/brain-segmentation-pytorch` U-Net (`in_channels=3, out_channels=1, init_features=32`) evaluated on `MR_Gd.nii.gz` (12 axial slices × 4 repeats = 48 timed runs, `CPUExecutionProvider`, `intra_op_num_threads=4`).

| Precision | Model Size (MB) | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| **FP32** | 29.61 | 137.87 | 138.20 | 162.22 | 228.73 |
| **INT8 (Dynamic QUInt8)** | 9.43 | 160.90 | 163.41 | 179.76 | 357.23 |

- **Disk Footprint Reduction:** `68.2%` (`29.61 MB -> 9.43 MB`)
- **Segmentation Parity (FP32 vs INT8 Mean Dice):** `1.0000`

---

## Quick Start (One-Command Docker Stack)

```bash
# 1. Download real open-source clinical NIfTI volumes (if not already present)
bash scripts/fetch_sample_data.sh

# 2. Build and start the C++17/FastAPI backend (:8000) + React/Nginx frontend (:8088)
docker compose -f docker/docker-compose.yml up --build
```

Open **http://localhost:8088** in your browser.

### Running Tests & Benchmarks Manually

```bash
# C++17 GoogleTest unit tests
docker run --rm medslice-backend ctest --test-dir /app/engine/build --output-on-failure

# C++17 / OpenMP real scan benchmarks + verification PNGs
docker run --rm -v "${PWD}/benchmarks:/app/benchmarks" medslice-backend \
  /app/engine/build/medslice_bench /app/data/CT_Abdo.nii.gz /app/benchmarks /app/data/MR_Gd.nii.gz

# FastAPI + pybind11 + ONNX Runtime integration tests
docker run --rm medslice-backend pytest -v /app/server/tests/test_api.py

# ONNX FP32 vs INT8 benchmark
docker run --rm -v "${PWD}/benchmarks:/app/benchmarks" medslice-backend \
  python /app/ai/benchmark_onnx.py
```

---

## Phase 2 Extension Points

- **Full DICOM Series Support:** Implement `DicomLoader` against [`IVolumeLoader`](engine/include/medslice/volume_loader.hpp) to parse directories of `.dcm` slices, sort by `ImagePositionPatient`, handle variable slice thickness, and populate `Volume3D` without touching `ComputeEngine`, FastAPI, or the frontend.
- **Full WebGL2 Volume Raymarching:** Add a `GET /api/volume/raw8` endpoint powered by `ComputeEngine::applyWindowLevelVolume` and mount a 3D `Data3DTexture` raymarcher shader inside [`ThreeDViewport.tsx`](web/src/components/ThreeDViewport.tsx).
