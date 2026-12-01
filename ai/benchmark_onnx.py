"""Real FP32 vs INT8 ONNX Runtime benchmark on real MR_Gd.nii.gz brain slices."""

from __future__ import annotations

import json
import os
from pathlib import Path
import resource
import sys
from typing import List

import numpy as np

# Ensure server/ (where _medslice_core.so is built) and repo root are importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "server"))

import _medslice_core as core  # noqa: E402
from ai.inference import OnnxSegmentationEngine, PrecisionType  # noqa: E402


def _get_peak_rss_mb() -> float:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a, b).sum())
    denom = float(a.sum() + b.sum())
    if denom == 0.0:
        return 1.0
    return (2.0 * inter) / denom


def _bench_precision(
    engine: OnnxSegmentationEngine,
    slice_stacks: List[list[np.ndarray]],
    precision: PrecisionType,
    warmup: int = 5,
    repeats: int = 4,
) -> dict:
    # Warmup
    for i in range(warmup):
        engine.infer_raw_prob(slice_stacks[i % len(slice_stacks)], precision=precision)

    latencies: List[float] = []
    masks: List[np.ndarray] = []
    for r in range(repeats):
        for stack in slice_stacks:
            prob_256, infer_ms = engine.infer_raw_prob(stack, precision=precision)
            latencies.append(infer_ms)
            if r == 0:
                masks.append(prob_256 >= 0.5)

    arr = np.asarray(latencies, dtype=np.float64)
    model_mb = engine.model_paths[precision].stat().st_size / (1024.0 * 1024.0)
    return {
        "precision": precision.upper(),
        "model_size_mb": round(model_mb, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "peak_rss_mb": round(_get_peak_rss_mb(), 2),
        "runs": len(latencies),
        "masks": masks,
    }


def main() -> None:
    scan_path = Path(os.environ.get("MEDSLICE_MRI_PATH", "/app/data/MR_Gd.nii.gz"))
    bench_dir = Path(os.environ.get("MEDSLICE_BENCH_DIR", "/app/benchmarks"))
    models_dir = Path(os.environ.get("MEDSLICE_MODELS_DIR", "/app/ai/models"))
    bench_dir.mkdir(parents=True, exist_ok=True)

    loader = core.NiftiLoader()
    vol = loader.load(str(scan_path))
    nz = vol.nz
    # Sample 12 real axial brain slices across the central brain region (25%..75%)
    indices = np.linspace(int(nz * 0.25), int(nz * 0.75), num=12, dtype=int).tolist()

    slice_stacks: List[list[np.ndarray]] = []
    for idx in indices:
        s_prev = core.ComputeEngine.extract_raw_slice(vol, core.Plane.AXIAL, max(0, idx - 1)).to_numpy()
        s_curr = core.ComputeEngine.extract_raw_slice(vol, core.Plane.AXIAL, idx).to_numpy()
        s_next = core.ComputeEngine.extract_raw_slice(vol, core.Plane.AXIAL, min(nz - 1, idx + 1)).to_numpy()
        slice_stacks.append([s_prev, s_curr, s_next])

    # Benchmark FP32 and INT8 in separate engine instances to capture accurate per-session Peak RSS
    fp32_engine = OnnxSegmentationEngine(models_dir=models_dir, intra_threads=4)
    fp32_res = _bench_precision(fp32_engine, slice_stacks, "fp32")

    int8_engine = OnnxSegmentationEngine(models_dir=models_dir, intra_threads=4)
    int8_res = _bench_precision(int8_engine, slice_stacks, "int8")

    dice_scores = [_dice(m1, m2) for m1, m2 in zip(fp32_res["masks"], int8_res["masks"])]
    mean_dice = float(np.mean(dice_scores))
    speedup = fp32_res["mean_ms"] / max(1e-6, int8_res["mean_ms"])
    size_reduction_pct = 100.0 * (1.0 - int8_res["model_size_mb"] / fp32_res["model_size_mb"])

    for d in (fp32_res, int8_res):
        d.pop("masks", None)

    summary = {
        "model": "mateuszbuda/brain-segmentation-pytorch U-Net (256x256, 3-channel)",
        "scan": scan_path.name,
        "volume_dims": list(vol.dims),
        "slices_evaluated": len(indices),
        "intra_op_threads": 4,
        "fp32": fp32_res,
        "int8": int8_res,
        "speedup_fp32_over_int8": round(speedup, 2),
        "size_reduction_pct": round(size_reduction_pct, 1),
        "fp32_int8_dice_agreement": round(mean_dice, 4),
    }

    json_path = bench_dir / "onnx_benchmarks.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    md = f"""# MedSlice3D ONNX Runtime Inference Benchmarks (FP32 vs. Dynamic INT8)

- **Model:** `mateuszbuda/brain-segmentation-pytorch` U-Net (`in_channels=3, out_channels=1, init_features=32`)
- **Dataset:** Real contrast-enhanced brain MRI `{scan_path.name}` (`{vol.nx} x {vol.ny} x {vol.nz}`, `{len(indices)}` axial slices x 4 repeats = {fp32_res['runs']} timed runs)
- **Runtime:** ONNX Runtime `CPUExecutionProvider` (`intra_op_num_threads=4`)
- **Timer:** `time.perf_counter()` around `InferenceSession.run()`

| Precision | Model Size (MB) | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| **FP32** | {fp32_res['model_size_mb']:.2f} | {fp32_res['mean_ms']:.2f} | {fp32_res['p50_ms']:.2f} | {fp32_res['p95_ms']:.2f} | {fp32_res['peak_rss_mb']:.2f} |
| **INT8 (Dynamic QUInt8)** | {int8_res['model_size_mb']:.2f} | {int8_res['mean_ms']:.2f} | {int8_res['p50_ms']:.2f} | {int8_res['p95_ms']:.2f} | {int8_res['peak_rss_mb']:.2f} |

### Comparison Summary
- **Model Disk Footprint Reduction:** `{size_reduction_pct:.1f}%` (`{fp32_res['model_size_mb']:.2f} MB -> {int8_res['model_size_mb']:.2f} MB`)
- **Mean Inference Ratio (FP32 / INT8):** `{speedup:.2f}x` (`{fp32_res['mean_ms']:.2f} ms` vs `{int8_res['mean_ms']:.2f} ms`)
- **Segmentation Parity (FP32 vs INT8 Mean Dice):** `{mean_dice:.4f}`
"""
    md_path = bench_dir / "onnx_benchmarks.md"
    md_path.write_text(md)
    print(f"Wrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
