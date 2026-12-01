# MedSlice3D ONNX Runtime Inference Benchmarks (FP32 vs. Dynamic INT8)

- **Model:** `mateuszbuda/brain-segmentation-pytorch` U-Net (`in_channels=3, out_channels=1, init_features=32`)
- **Dataset:** Real contrast-enhanced brain MRI `MR_Gd.nii.gz` (`176 x 188 x 144`, `12` axial slices x 4 repeats = 48 timed runs)
- **Runtime:** ONNX Runtime `CPUExecutionProvider` (`intra_op_num_threads=4`)
- **Timer:** `time.perf_counter()` around `InferenceSession.run()`

| Precision | Model Size (MB) | Mean Latency (ms) | P50 Latency (ms) | P95 Latency (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| **FP32** | 29.61 | 137.87 | 138.20 | 162.22 | 228.73 |
| **INT8 (Dynamic QUInt8)** | 9.43 | 160.90 | 163.41 | 179.76 | 357.23 |

### Comparison Summary
- **Model Disk Footprint Reduction:** `68.2%` (`29.61 MB -> 9.43 MB`)
- **Mean Inference Ratio (FP32 / INT8):** `0.86x` (`137.87 ms` vs `160.90 ms`)
- **Segmentation Parity (FP32 vs INT8 Mean Dice):** `1.0000`
