"""Export pretrained mateuszbuda/brain-segmentation-pytorch U-Net to ONNX FP32 and INT8."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
import torch


def export_models(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_raw_path = output_dir / "unet_fp32_raw.onnx"
    fp32_path = output_dir / "unet_fp32.onnx"
    int8_path = output_dir / "unet_int8.onnx"

    print("Loading pretrained mateuszbuda/brain-segmentation-pytorch U-Net...")
    model = torch.hub.load(
        "mateuszbuda/brain-segmentation-pytorch",
        "unet",
        in_channels=3,
        out_channels=1,
        init_features=32,
        pretrained=True,
        trust_repo=True,
    )
    model.eval()

    dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy).numpy()
    print(
        f"PyTorch output stats: shape={torch_out.shape}, "
        f"min={torch_out.min():.4f}, max={torch_out.max():.4f}"
    )

    print(f"Exporting FP32 ONNX model to {fp32_raw_path}...")
    torch.onnx.export(
        model,
        dummy,
        str(fp32_raw_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["mask_prob"],
        dynamic_axes={"input": {0: "batch"}, "mask_prob": {0: "batch"}},
    )

    # Run ORT quantization preprocessing (shape inference + graph optimization) to produce clean FP32
    print(f"Preprocessing graph into {fp32_path}...")
    quant_pre_process(
        input_model_path=str(fp32_raw_path),
        output_model_path=str(fp32_path),
        skip_symbolic_shape=False,
    )
    if fp32_raw_path.exists():
        fp32_raw_path.unlink()

    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)

    print(f"Generating dynamically quantized INT8 model at {int8_path}...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul"],
    )

    # Sanity-check both exported models in ONNX Runtime CPUExecutionProvider
    test_np = dummy.numpy().astype(np.float32)
    for label, path in [("FP32", fp32_path), ("INT8", int8_path)]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": test_np})[0]
        size_mb = path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[{label}] size={size_mb:.2f} MB | output shape={out.shape} | "
            f"min={out.min():.4f} max={out.max():.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
    )
    args = parser.parse_args()
    export_models(args.output_dir)


if __name__ == "__main__":
    main()
