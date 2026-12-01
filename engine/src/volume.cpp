#include "medslice/volume.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace medslice {

Volume3D::Volume3D(std::vector<int16_t> voxels,
                   std::array<int, 3> dims,
                   std::array<float, 3> spacing_mm,
                   std::string source_path)
    : voxels_(std::move(voxels)),
      dims_(dims),
      spacing_mm_(spacing_mm),
      source_path_(std::move(source_path)) {
    if (dims_[0] <= 0 || dims_[1] <= 0 || dims_[2] <= 0) {
        throw std::invalid_argument("Volume3D dimensions must be strictly positive");
    }
    const std::size_t expected =
        static_cast<std::size_t>(dims_[0]) *
        static_cast<std::size_t>(dims_[1]) *
        static_cast<std::size_t>(dims_[2]);
    if (voxels_.size() != expected) {
        throw std::invalid_argument("Volume3D voxel buffer size does not match dimensions");
    }

    for (int i = 0; i < 3; ++i) {
        if (spacing_mm_[i] <= 0.0f) {
            spacing_mm_[i] = 1.0f;
        }
    }

    int16_t lo = std::numeric_limits<int16_t>::max();
    int16_t hi = std::numeric_limits<int16_t>::min();
    for (int16_t v : voxels_) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    min_val_ = lo;
    max_val_ = hi;
}

}  // namespace medslice
