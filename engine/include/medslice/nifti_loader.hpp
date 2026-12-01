#pragma once

#include "medslice/volume_loader.hpp"

#include <string>

namespace medslice {

/// Pure C++17 NIfTI-1 (.nii and .nii.gz) loader powered by zlib.
class NiftiLoader final : public IVolumeLoader {
public:
    bool supports(const std::string& path) const override;
    Volume3D load(const std::string& path) const override;
};

}  // namespace medslice
