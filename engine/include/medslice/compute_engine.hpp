#pragma once

#include "medslice/volume.hpp"

#include <cstdint>
#include <vector>

namespace medslice {

enum class Plane : int {
    AXIAL = 0,
    SAGITTAL = 1,
    CORONAL = 2,
};

struct SliceResult {
    int width{0};
    int height{0};
    float spacing_x{1.0f};
    float spacing_y{1.0f};
    double compute_ms{0.0};
    std::vector<uint8_t> pixels;
};

struct RawSliceResult {
    int width{0};
    int height{0};
    float spacing_x{1.0f};
    float spacing_y{1.0f};
    std::vector<int16_t> voxels;
};

struct VolumeWLResult {
    double compute_ms{0.0};
    std::vector<uint8_t> voxels;
};

struct IsosurfaceResult {
    int point_count{0};
    double compute_ms{0.0};
    std::vector<float> points_xyz;  // Interleaved (x_mm, y_mm, z_mm) centered at origin
};

/// Multi-threaded C++17 / OpenMP medical imaging compute kernels.
class ComputeEngine {
public:
    /// Return effective OpenMP hardware thread count.
    static int maxThreads() noexcept;

    /// Apply Hounsfield Unit / intensity Window & Level to a single scalar voxel.
    static inline uint8_t windowLevelVoxel(int16_t val, float ww, float wl) noexcept {
        const float safe_ww = (ww < 1.0f) ? 1.0f : ww;
        const float low = wl - 0.5f * safe_ww;
        const float norm = (static_cast<float>(val) - low) / safe_ww;
        if (norm <= 0.0f) return 0;
        if (norm >= 1.0f) return 255;
        return static_cast<uint8_t>(norm * 255.0f + 0.5f);
    }

    /// Extract a window/leveled 2D MPR slice along the specified orthogonal plane.
    static SliceResult extractSlice(const Volume3D& vol,
                                    Plane plane,
                                    int index,
                                    float ww,
                                    float wl,
                                    int num_threads = 0);

    /// Extract a raw int16_t 2D MPR slice (used by ONNX preprocessing).
    static RawSliceResult extractRawSlice(const Volume3D& vol,
                                          Plane plane,
                                          int index);

    /// Compute Maximum Intensity Projection across [center - slab/2, center + slab/2].
    static SliceResult computeMIP(const Volume3D& vol,
                                  Plane plane,
                                  int center_index,
                                  int slab_thickness,
                                  float ww,
                                  float wl,
                                  int num_threads = 0);

    /// Apply Window/Level across every voxel in the 3D volume in parallel.
    static VolumeWLResult applyWindowLevelVolume(const Volume3D& vol,
                                                 float ww,
                                                 float wl,
                                                 int num_threads = 0);

    /// Reconstruct all slices along a plane in parallel and return elapsed ms.
    static double benchmarkFullMPR(const Volume3D& vol,
                                   Plane plane,
                                   float ww,
                                   float wl,
                                   int num_threads = 0);

    /// Extract 6-connected boundary points above threshold in centered physical mm coordinates.
    static IsosurfaceResult extractIsosurfacePoints(const Volume3D& vol,
                                                   int16_t threshold,
                                                   int stride = 2,
                                                   int max_points = 60000,
                                                   int num_threads = 0);

    /// Bilinearly resample a 2D slice to square-pixel physical aspect ratio for PNG export.
    static SliceResult resampleIsotropic(const SliceResult& src);
};

}  // namespace medslice
