#include "medslice/compute_engine.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace medslice {

namespace {

using Clock = std::chrono::steady_clock;

inline int resolveThreads(int num_threads) noexcept {
    if (num_threads <= 0) {
        return std::max(1, omp_get_max_threads());
    }
    return num_threads;
}

struct PlaneSpec {
    int width{0};
    int height{0};
    int depth{0};
    float spacing_x{1.0f};
    float spacing_y{1.0f};
};

PlaneSpec describePlane(const Volume3D& vol, Plane plane) {
    switch (plane) {
        case Plane::AXIAL:
            return {vol.nx(), vol.ny(), vol.nz(), vol.sx(), vol.sy()};
        case Plane::SAGITTAL:
            return {vol.ny(), vol.nz(), vol.nx(), vol.sy(), vol.sz()};
        case Plane::CORONAL:
            return {vol.nx(), vol.nz(), vol.ny(), vol.sx(), vol.sz()};
        default:
            throw std::invalid_argument("ComputeEngine: invalid plane enum");
    }
}

/// Map 2D display pixel (col, row) + slice index to 3D volume (x, y, z).
/// Row 0 is superior/anterior top of viewport for radiological orientation.
inline int16_t samplePlaneVoxel(const Volume3D& vol,
                                Plane plane,
                                int slice_idx,
                                int col,
                                int row) noexcept {
    switch (plane) {
        case Plane::AXIAL:
            return vol.at(col, vol.ny() - 1 - row, slice_idx);
        case Plane::SAGITTAL:
            return vol.at(slice_idx, col, vol.nz() - 1 - row);
        case Plane::CORONAL:
            return vol.at(col, slice_idx, vol.nz() - 1 - row);
        default:
            return 0;
    }
}

inline int clampIndex(int idx, int depth) {
    if (depth <= 0) {
        throw std::invalid_argument("ComputeEngine: empty volume axis");
    }
    return std::clamp(idx, 0, depth - 1);
}

}  // namespace

int ComputeEngine::maxThreads() noexcept {
    return std::max(1, omp_get_max_threads());
}

SliceResult ComputeEngine::extractSlice(const Volume3D& vol,
                                        Plane plane,
                                        int index,
                                        float ww,
                                        float wl,
                                        int num_threads) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::extractSlice: volume is empty");
    }
    const PlaneSpec spec = describePlane(vol, plane);
    const int slice_idx = clampIndex(index, spec.depth);
    const int threads = resolveThreads(num_threads);

    SliceResult res;
    res.width = spec.width;
    res.height = spec.height;
    res.spacing_x = spec.spacing_x;
    res.spacing_y = spec.spacing_y;
    res.pixels.resize(static_cast<std::size_t>(spec.width) * static_cast<std::size_t>(spec.height));

    const auto t0 = Clock::now();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int row = 0; row < spec.height; ++row) {
        uint8_t* dst = res.pixels.data() + static_cast<std::size_t>(row) * spec.width;
        for (int col = 0; col < spec.width; ++col) {
            const int16_t val = samplePlaneVoxel(vol, plane, slice_idx, col, row);
            dst[col] = windowLevelVoxel(val, ww, wl);
        }
    }
    const auto t1 = Clock::now();
    res.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

RawSliceResult ComputeEngine::extractRawSlice(const Volume3D& vol, Plane plane, int index) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::extractRawSlice: volume is empty");
    }
    const PlaneSpec spec = describePlane(vol, plane);
    const int slice_idx = clampIndex(index, spec.depth);

    RawSliceResult res;
    res.width = spec.width;
    res.height = spec.height;
    res.spacing_x = spec.spacing_x;
    res.spacing_y = spec.spacing_y;
    res.voxels.resize(static_cast<std::size_t>(spec.width) * static_cast<std::size_t>(spec.height));

    for (int row = 0; row < spec.height; ++row) {
        int16_t* dst = res.voxels.data() + static_cast<std::size_t>(row) * spec.width;
        for (int col = 0; col < spec.width; ++col) {
            dst[col] = samplePlaneVoxel(vol, plane, slice_idx, col, row);
        }
    }
    return res;
}

SliceResult ComputeEngine::computeMIP(const Volume3D& vol,
                                      Plane plane,
                                      int center_index,
                                      int slab_thickness,
                                      float ww,
                                      float wl,
                                      int num_threads) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::computeMIP: volume is empty");
    }
    const PlaneSpec spec = describePlane(vol, plane);
    const int center = clampIndex(center_index, spec.depth);
    const int safe_slab = std::max(1, slab_thickness);
    const int half = safe_slab / 2;
    const int start = std::max(0, center - half);
    const int end = std::min(spec.depth - 1, center + (safe_slab - 1 - half));
    const int threads = resolveThreads(num_threads);

    SliceResult res;
    res.width = spec.width;
    res.height = spec.height;
    res.spacing_x = spec.spacing_x;
    res.spacing_y = spec.spacing_y;
    res.pixels.resize(static_cast<std::size_t>(spec.width) * static_cast<std::size_t>(spec.height));

    const auto t0 = Clock::now();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int row = 0; row < spec.height; ++row) {
        uint8_t* dst = res.pixels.data() + static_cast<std::size_t>(row) * spec.width;
        for (int col = 0; col < spec.width; ++col) {
            int16_t peak = std::numeric_limits<int16_t>::min();
            for (int s = start; s <= end; ++s) {
                const int16_t v = samplePlaneVoxel(vol, plane, s, col, row);
                if (v > peak) peak = v;
            }
            dst[col] = windowLevelVoxel(peak, ww, wl);
        }
    }
    const auto t1 = Clock::now();
    res.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

VolumeWLResult ComputeEngine::applyWindowLevelVolume(const Volume3D& vol,
                                                     float ww,
                                                     float wl,
                                                     int num_threads) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::applyWindowLevelVolume: volume is empty");
    }
    const int threads = resolveThreads(num_threads);
    const std::size_t n = vol.voxel_count();
    const int16_t* src = vol.data();

    VolumeWLResult res;
    res.voxels.resize(n);
    uint8_t* dst = res.voxels.data();

    const float safe_ww = (ww < 1.0f) ? 1.0f : ww;
    const float inv_ww = 255.0f / safe_ww;
    const float low = wl - 0.5f * safe_ww;

    const auto t0 = Clock::now();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
        const float scaled = (static_cast<float>(src[i]) - low) * inv_ww;
        if (scaled <= 0.0f) {
            dst[i] = 0;
        } else if (scaled >= 255.0f) {
            dst[i] = 255;
        } else {
            dst[i] = static_cast<uint8_t>(scaled + 0.5f);
        }
    }
    const auto t1 = Clock::now();
    res.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

double ComputeEngine::benchmarkFullMPR(const Volume3D& vol,
                                       Plane plane,
                                       float ww,
                                       float wl,
                                       int num_threads) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::benchmarkFullMPR: volume is empty");
    }
    const PlaneSpec spec = describePlane(vol, plane);
    const int threads = resolveThreads(num_threads);
    const std::size_t slice_bytes =
        static_cast<std::size_t>(spec.width) * static_cast<std::size_t>(spec.height);
    std::vector<uint8_t> stack(slice_bytes * static_cast<std::size_t>(spec.depth));

    const auto t0 = Clock::now();
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int s = 0; s < spec.depth; ++s) {
        uint8_t* slice_dst = stack.data() + static_cast<std::size_t>(s) * slice_bytes;
        for (int row = 0; row < spec.height; ++row) {
            uint8_t* row_dst = slice_dst + static_cast<std::size_t>(row) * spec.width;
            for (int col = 0; col < spec.width; ++col) {
                row_dst[col] = windowLevelVoxel(samplePlaneVoxel(vol, plane, s, col, row), ww, wl);
            }
        }
    }
    const auto t1 = Clock::now();
    // Prevent dead-code elimination by reading a volatile sink byte.
    volatile uint8_t sink = stack[stack.size() / 2];
    (void)sink;
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

IsosurfaceResult ComputeEngine::extractIsosurfacePoints(const Volume3D& vol,
                                                       int16_t threshold,
                                                       int stride,
                                                       int max_points,
                                                       int num_threads) {
    if (vol.empty()) {
        throw std::invalid_argument("ComputeEngine::extractIsosurfacePoints: volume is empty");
    }
    const int safe_stride = std::max(1, stride);
    const int safe_max = std::max(1, max_points);
    const int threads = resolveThreads(num_threads);

    const int nx = vol.nx();
    const int ny = vol.ny();
    const int nz = vol.nz();
    const float cx = 0.5f * static_cast<float>(nx - 1);
    const float cy = 0.5f * static_cast<float>(ny - 1);
    const float cz = 0.5f * static_cast<float>(nz - 1);

    std::vector<std::vector<float>> thread_pts(static_cast<std::size_t>(threads));

    const auto t0 = Clock::now();
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
        const int tid = omp_get_thread_num();
        auto& local = thread_pts[static_cast<std::size_t>(tid)];

#pragma omp for schedule(dynamic, 2) nowait
        for (int z = safe_stride; z < nz - safe_stride; z += safe_stride) {
            for (int y = safe_stride; y < ny - safe_stride; y += safe_stride) {
                for (int x = safe_stride; x < nx - safe_stride; x += safe_stride) {
                    const int16_t v = vol.at(x, y, z);
                    if (v < threshold) continue;

                    const bool is_surface =
                        vol.at(x - safe_stride, y, z) < threshold ||
                        vol.at(x + safe_stride, y, z) < threshold ||
                        vol.at(x, y - safe_stride, z) < threshold ||
                        vol.at(x, y + safe_stride, z) < threshold ||
                        vol.at(x, y, z - safe_stride) < threshold ||
                        vol.at(x, y, z + safe_stride) < threshold;

                    if (is_surface) {
                        local.push_back((static_cast<float>(x) - cx) * vol.sx());
                        local.push_back((static_cast<float>(y) - cy) * vol.sy());
                        local.push_back((static_cast<float>(z) - cz) * vol.sz());
                    }
                }
            }
        }
    }

    std::size_t total_points = 0;
    for (const auto& vec : thread_pts) {
        total_points += vec.size() / 3;
    }

    std::vector<float> all_pts;
    all_pts.reserve(total_points * 3);
    for (const auto& vec : thread_pts) {
        all_pts.insert(all_pts.end(), vec.begin(), vec.end());
    }

    IsosurfaceResult res;
    if (total_points <= static_cast<std::size_t>(safe_max)) {
        res.point_count = static_cast<int>(total_points);
        res.points_xyz = std::move(all_pts);
    } else {
        // Uniformly subsample to respect max_points budget while preserving global shape.
        res.point_count = safe_max;
        res.points_xyz.reserve(static_cast<std::size_t>(safe_max) * 3);
        const double step = static_cast<double>(total_points) / static_cast<double>(safe_max);
        for (int i = 0; i < safe_max; ++i) {
            const std::size_t idx =
                std::min(total_points - 1, static_cast<std::size_t>(static_cast<double>(i) * step));
            res.points_xyz.push_back(all_pts[idx * 3 + 0]);
            res.points_xyz.push_back(all_pts[idx * 3 + 1]);
            res.points_xyz.push_back(all_pts[idx * 3 + 2]);
        }
    }

    const auto t1 = Clock::now();
    res.compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

SliceResult ComputeEngine::resampleIsotropic(const SliceResult& src) {
    if (src.width <= 0 || src.height <= 0 || src.pixels.empty()) {
        return src;
    }
    const float min_sp = std::min(src.spacing_x, src.spacing_y);
    if (min_sp <= 0.0f) {
        return src;
    }
    const double phys_w = static_cast<double>(src.width) * static_cast<double>(src.spacing_x);
    const double phys_h = static_cast<double>(src.height) * static_cast<double>(src.spacing_y);
    const int out_w = std::max(1, static_cast<int>(std::llround(phys_w / min_sp)));
    const int out_h = std::max(1, static_cast<int>(std::llround(phys_h / min_sp)));

    if (out_w == src.width && out_h == src.height) {
        return src;
    }

    SliceResult out;
    out.width = out_w;
    out.height = out_h;
    out.spacing_x = min_sp;
    out.spacing_y = min_sp;
    out.compute_ms = src.compute_ms;
    out.pixels.resize(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h));

    for (int y = 0; y < out_h; ++y) {
        const float sy = (out_h > 1)
                             ? static_cast<float>(y) * static_cast<float>(src.height - 1) /
                                   static_cast<float>(out_h - 1)
                             : 0.0f;
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(src.height - 1, y0 + 1);
        const float fy = sy - static_cast<float>(y0);

        for (int x = 0; x < out_w; ++x) {
            const float sx = (out_w > 1)
                                 ? static_cast<float>(x) * static_cast<float>(src.width - 1) /
                                       static_cast<float>(out_w - 1)
                                 : 0.0f;
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(src.width - 1, x0 + 1);
            const float fx = sx - static_cast<float>(x0);

            const float p00 = src.pixels[static_cast<std::size_t>(y0) * src.width + x0];
            const float p10 = src.pixels[static_cast<std::size_t>(y0) * src.width + x1];
            const float p01 = src.pixels[static_cast<std::size_t>(y1) * src.width + x0];
            const float p11 = src.pixels[static_cast<std::size_t>(y1) * src.width + x1];

            const float top = p00 + fx * (p10 - p00);
            const float bot = p01 + fx * (p11 - p01);
            const float val = top + fy * (bot - top);
            out.pixels[static_cast<std::size_t>(y) * out_w + x] =
                static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
        }
    }
    return out;
}

}  // namespace medslice
