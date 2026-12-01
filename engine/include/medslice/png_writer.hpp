#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace medslice {

/// Minimal zlib-powered 8-bit grayscale PNG writer (zero external image dependencies).
void writeGrayscalePng(const std::string& path,
                       int width,
                       int height,
                       const std::vector<uint8_t>& pixels);

}  // namespace medslice
