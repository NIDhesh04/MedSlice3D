"""ONNX Runtime FP32 / INT8 2D medical segmentation engine."""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Dict, Literal

import numpy as np
import onnxruntime as ort
from PIL import Image

PrecisionType = Literal["fp32", "int8"]
MODEL_SIZE = 256


@dataclass
class InferenceResult:
    mask_bytes: bytes
    width: int
    height: int
    infer_ms: float
    confidence: float
    max_prob: float
    coverage_pct: float
    foreground_pixels: int
    precision: PrecisionType


def _zscore_normalize(slice_2d: np.ndarray) -> np.ndarray:
    arr = slice_2d.astype(np.float32)
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mean) / std


def _resize_float_2d(arr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    resized = img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


class OnnxSegmentationEngine:
    """Manages cached ONNX Runtime sessions for FP32 and INT8 U-Net inference."""

    def __init__(
        self,
        models_dir: Path | None = None,
        intra_threads: int = 4,
        single_session_mode: bool = False,
    ) -> None:
        base = models_dir or (Path(__file__).resolve().parent / "models")
        self.model_paths: Dict[PrecisionType, Path] = {
            "fp32": base / "unet_fp32.onnx",
            "int8": base / "unet_int8.onnx",
        }
        self._intra_threads = max(1, intra_threads)
        self._single_session_mode = single_session_mode
        self._sessions: Dict[PrecisionType, ort.InferenceSession] = {}

    def get_session(self, precision: PrecisionType) -> ort.InferenceSession:
        if precision not in self.model_paths:
            raise ValueError(f"Unsupported precision: {precision}")
        if precision not in self._sessions:
            if self._single_session_mode and self._sessions:
                self._sessions.clear()
                gc.collect()
            path = self.model_paths[precision]
            if not path.exists():
                raise FileNotFoundError(f"ONNX model not found: {path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self._intra_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sessions[precision] = ort.InferenceSession(
                str(path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return self._sessions[precision]

    def build_input_tensor(self, slices_3: list[np.ndarray]) -> np.ndarray:
        """Build (1, 3, 256, 256) float32 tensor from 3 adjacent native int16 slices."""
        if len(slices_3) != 3:
            raise ValueError("Expected exactly 3 adjacent slices for 3-channel U-Net")
        channels = []
        for s in slices_3:
            norm = _zscore_normalize(s)
            resized = _resize_float_2d(norm, MODEL_SIZE, MODEL_SIZE)
            channels.append(resized)
        tensor = np.stack(channels, axis=0)[np.newaxis, ...].astype(np.float32)
        return np.ascontiguousarray(tensor)

    def infer_raw_prob(
        self,
        slices_3: list[np.ndarray],
        precision: PrecisionType = "fp32",
    ) -> tuple[np.ndarray, float]:
        """Run model and return (256x256 float32 probability map, pure session.run ms)."""
        session = self.get_session(precision)
        input_name = session.get_inputs()[0].name
        tensor = self.build_input_tensor(slices_3)

        t0 = time.perf_counter()
        output = session.run(None, {input_name: tensor})[0]
        t1 = time.perf_counter()

        prob_256 = np.squeeze(output).astype(np.float32)
        # Safety check: if logits were ever produced outside [0, 1], apply sigmoid
        if float(prob_256.min()) < -0.01 or float(prob_256.max()) > 1.01:
            prob_256 = 1.0 / (1.0 + np.exp(-np.clip(prob_256, -30.0, 30.0)))
        return prob_256, (t1 - t0) * 1000.0

    def segment_slice(
        self,
        slices_3: list[np.ndarray],
        precision: PrecisionType = "fp32",
        threshold: float = 0.5,
    ) -> InferenceResult:
        """Run inference and resize binary mask back to the native (H, W) slice."""
        native_h, native_w = slices_3[1].shape
        prob_256, infer_ms = self.infer_raw_prob(slices_3, precision=precision)
        prob_native = _resize_float_2d(prob_256, native_w, native_h)

        mask_bool = prob_native >= float(threshold)
        fg_count = int(mask_bool.sum())
        total_pixels = int(native_h * native_w)
        max_prob = float(prob_native.max()) if total_pixels > 0 else 0.0
        confidence = (
            float(prob_native[mask_bool].mean()) if fg_count > 0 else max_prob
        )
        coverage_pct = (100.0 * fg_count / total_pixels) if total_pixels > 0 else 0.0

        mask_u8 = (mask_bool.astype(np.uint8) * 255).tobytes()
        return InferenceResult(
            mask_bytes=mask_u8,
            width=native_w,
            height=native_h,
            infer_ms=infer_ms,
            confidence=confidence,
            max_prob=max_prob,
            coverage_pct=coverage_pct,
            foreground_pixels=fg_count,
            precision=precision,
        )
