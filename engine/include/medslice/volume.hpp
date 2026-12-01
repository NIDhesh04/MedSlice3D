#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace medslice {

/// RAII 3D scalar volume owning contiguous int16_t voxel storage in x-fastest order.
/// Layout: index(x, y, z) = z * nx * ny + y * nx + x.
class Volume3D {
public:
    Volume3D() = default;

    /// Construct a Volume3D taking ownership of voxel data and computing min/max bounds.
    Volume3D(std::vector<int16_t> voxels,
             std::array<int, 3> dims,
             std::array<float, 3> spacing_mm,
             std::string source_path = "");

    ~Volume3D() = default;

    // Move-only semantics to prevent accidental multi-hundred-MB deep copies.
    Volume3D(Volume3D&&) noexcept = default;
    Volume3D& operator=(Volume3D&&) noexcept = default;
    Volume3D(const Volume3D&) = delete;
    Volume3D& operator=(const Volume3D&) = delete;

    /// Bounds-checked in release via caller invariants; direct x-fastest indexing.
    inline int16_t at(int x, int y, int z) const noexcept {
        const std::size_t idx =
            static_cast<std::size_t>(z) * static_cast<std::size_t>(dims_[0]) *
                static_cast<std::size_t>(dims_[1]) +
            static_cast<std::size_t>(y) * static_cast<std::size_t>(dims_[0]) +
            static_cast<std::size_t>(x);
        return voxels_[idx];
    }

    const std::array<int, 3>& dims() const noexcept { return dims_; }
    int nx() const noexcept { return dims_[0]; }
    int ny() const noexcept { return dims_[1]; }
    int nz() const noexcept { return dims_[2]; }

    const std::array<float, 3>& spacing_mm() const noexcept { return spacing_mm_; }
    float sx() const noexcept { return spacing_mm_[0]; }
    float sy() const noexcept { return spacing_mm_[1]; }
    float sz() const noexcept { return spacing_mm_[2]; }

    int16_t min_val() const noexcept { return min_val_; }
    int16_t max_val() const noexcept { return max_val_; }

    /// Heuristic check for Hounsfield Unit CT volumes (air around -1000 HU).
    bool is_ct_likely() const noexcept { return min_val_ < -300; }

    std::size_t voxel_count() const noexcept { return voxels_.size(); }
    std::size_t memory_bytes() const noexcept { return voxels_.size() * sizeof(int16_t); }
    bool empty() const noexcept { return voxels_.empty(); }

    const std::vector<int16_t>& voxels() const noexcept { return voxels_; }
    const int16_t* data() const noexcept { return voxels_.data(); }
    const std::string& source_path() const noexcept { return source_path_; }

private:
    std::vector<int16_t> voxels_;
    std::array<int, 3> dims_{0, 0, 0};
    std::array<float, 3> spacing_mm_{1.0f, 1.0f, 1.0f};
    int16_t min_val_{0};
    int16_t max_val_{0};
    std::string source_path_;
};

}  // namespace medslice
