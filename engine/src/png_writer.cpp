#include "medslice/png_writer.hpp"

#include <zlib.h>

#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace medslice {

namespace {

void appendUint32BE(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

void writeChunk(std::vector<uint8_t>& out,
                const char tag[4],
                const uint8_t* data,
                uint32_t length) {
    appendUint32BE(out, length);
    const std::size_t tag_offset = out.size();
    out.insert(out.end(), tag, tag + 4);
    if (length > 0 && data != nullptr) {
        out.insert(out.end(), data, data + length);
    }
    const uLong crc = crc32(0L, out.data() + tag_offset, static_cast<uInt>(4 + length));
    appendUint32BE(out, static_cast<uint32_t>(crc));
}

}  // namespace

void writeGrayscalePng(const std::string& path,
                       int width,
                       int height,
                       const std::vector<uint8_t>& pixels) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("writeGrayscalePng: invalid image dimensions");
    }
    if (pixels.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height)) {
        throw std::invalid_argument("writeGrayscalePng: pixel buffer size mismatch");
    }

    // Build filtered scanlines (filter type 0 = None per row).
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<std::size_t>(height) * (static_cast<std::size_t>(width) + 1));
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);
        const uint8_t* row = pixels.data() + static_cast<std::size_t>(y) * width;
        raw.insert(raw.end(), row, row + width);
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> compressed(comp_bound);
    if (compress2(compressed.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()), 6) !=
        Z_OK) {
        throw std::runtime_error("writeGrayscalePng: zlib compress2 failed");
    }
    compressed.resize(comp_bound);

    std::vector<uint8_t> png;
    const std::array<uint8_t, 8> sig{137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig.begin(), sig.end());

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    appendUint32BE(ihdr, static_cast<uint32_t>(width));
    appendUint32BE(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(0);  // color type 0: grayscale
    ihdr.push_back(0);  // compression
    ihdr.push_back(0);  // filter
    ihdr.push_back(0);  // interlace
    writeChunk(png, "IHDR", ihdr.data(), static_cast<uint32_t>(ihdr.size()));

    writeChunk(png, "IDAT", compressed.data(), static_cast<uint32_t>(compressed.size()));
    writeChunk(png, "IEND", nullptr, 0);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("writeGrayscalePng: failed to open output path: " + path);
    }
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!ofs) {
        throw std::runtime_error("writeGrayscalePng: failed writing PNG bytes: " + path);
    }
}

}  // namespace medslice
