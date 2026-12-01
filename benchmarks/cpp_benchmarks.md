# MedSlice3D C++17 / OpenMP Compute Benchmarks

- **CPU:** AMD Ryzen 7 8845HS w/ Radeon 780M Graphics
- **Hardware Threads Available:** 16
- **Compiler Flags:** `-O3 -fopenmp` (C++17, Linux)
- **Timer:** `std::chrono::steady_clock` (median of timed runs after warmup)

## Volume: `CT_Abdo.nii.gz`

- **Dimensions:** `255 x 178 x 256` (22.16 MB in `int16_t`)
- **Voxel Spacing (mm):** `1.494 x 1.490 x 1.494`
- **Intensity Range:** `[-1024, 3302]`
- **NIfTI-1 (`zlib`) Load Time:** `294.23 ms`
- **Peak RSS Memory:** `48.50 MB`
- **Peak Multi-Thread Speedup (1T vs 16T):** **6.16x** (Full-Vol WL), **4.68x** (Full Sagittal MPR), **4.38x** (Full Coronal MPR), **3.35x** (24-slice MIP)

| Threads | Full-Vol WL (ms) | Speedup | Full Axial MPR (ms) | Full Sagittal MPR (ms) | Speedup (Sag) | Full Coronal MPR (ms) | 24-Slice MIP (ms) | Single Axial Slice (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.54 | 1.00x | 38.85 | 79.14 | 1.00x | 22.01 | 1.337 | 0.080 |
| 2 | 7.26 | 2.00x | 16.41 | 32.66 | 2.42x | 13.12 | 1.300 | 0.072 |
| 4 | 4.21 | 3.45x | 8.32 | 53.54 | 1.48x | 10.00 | 0.762 | 0.045 |
| 8 | 3.99 | 3.65x | 9.14 | 24.65 | 3.21x | 5.88 | 0.350 | 0.035 |
| 16 | 2.36 | 6.16x | 4.04 | 16.91 | 4.68x | 5.03 | 0.399 | 0.142 |

## Volume: `MR_Gd.nii.gz`

- **Dimensions:** `176 x 188 x 144` (9.09 MB in `int16_t`)
- **Voxel Spacing (mm):** `0.977 x 0.977 x 1.003`
- **Intensity Range:** `[0, 1653]`
- **NIfTI-1 (`zlib`) Load Time:** `46.15 ms`
- **Peak RSS Memory:** `48.50 MB`
- **Peak Multi-Thread Speedup (1T vs 16T):** **4.22x** (Full-Vol WL), **5.45x** (Full Sagittal MPR), **3.91x** (Full Coronal MPR), **2.54x** (24-slice MIP)

| Threads | Full-Vol WL (ms) | Speedup | Full Axial MPR (ms) | Full Sagittal MPR (ms) | Speedup (Sag) | Full Coronal MPR (ms) | 24-Slice MIP (ms) | Single Axial Slice (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.41 | 1.00x | 10.02 | 13.34 | 1.00x | 7.63 | 0.993 | 0.062 |
| 2 | 2.22 | 1.98x | 4.47 | 6.38 | 2.09x | 3.71 | 0.466 | 0.030 |
| 4 | 1.20 | 3.66x | 2.40 | 3.28 | 4.07x | 2.67 | 0.465 | 0.028 |
| 8 | 1.23 | 3.58x | 2.32 | 2.93 | 4.56x | 1.98 | 0.281 | 0.016 |
| 16 | 1.05 | 4.22x | 3.04 | 2.45 | 5.45x | 1.95 | 0.391 | 0.123 |

