#pragma once

#include "medslice/volume.hpp"

#include <stdexcept>
#include <string>

namespace medslice {

/// Abstract interface for volume loaders (NIfTI-1, future DICOM series, etc.).
class IVolumeLoader {
public:
    virtual ~IVolumeLoader() = default;

    /// Return true if this loader handles the given file or directory path.
    virtual bool supports(const std::string& path) const = 0;

    /// Load a 3D volume from disk into RAII-managed Volume3D storage.
    virtual Volume3D load(const std::string& path) const = 0;
};

/// Clean Phase-2 stub for DICOM series directory loading.
/// Planned extension: scan directory for SOPInstanceUIDs, sort by ImagePositionPatient
/// projected onto slice normal, and apply RescaleSlope / RescaleIntercept.
class DicomLoader final : public IVolumeLoader {
public:
    bool supports(const std::string& path) const override {
        return path.size() >= 4 &&
               (path.rfind(".dcm") == path.size() - 4 ||
                path.rfind(".DCM") == path.size() - 4);
    }

    Volume3D load(const std::string& /*path*/) const override {
        throw std::runtime_error(
            "DicomLoader: DICOM series loader not yet implemented (Phase 2 extension point)");
    }
};

}  // namespace medslice
