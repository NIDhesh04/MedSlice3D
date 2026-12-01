#include "medslice/nifti_loader.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace medslice {

namespace {

#pragma pack(push, 1)
struct Nifti1Header {
    int32_t sizeof_hdr;       // 0: must be 348 (or byte-swapped 0x5c010000)
    char data_type[10];       // 4
    char db_name[18];         // 14
    int32_t extents;          // 32
    int16_t session_error;    // 36
    char regular;             // 38
    char dim_info;            // 39
    int16_t dim[8];           // 40: dim[0] = ndim, dim[1..7] = axis lengths
    float intent_p1;          // 56
    float intent_p2;          // 60
    float intent_p3;          // 64
    int16_t intent_code;      // 68
    int16_t datatype;         // 70
    int16_t bitpix;           // 72
    int16_t slice_start;      // 74
    float pixdim[8];          // 76: pixdim[1..3] = voxel spacing in mm
    float vox_offset;         // 108: byte offset into data (typically 352)
    float scl_slope;          // 112
    float scl_inter;          // 116
    int16_t slice_end;        // 120
    char slice_code;          // 122
    char xyzt_units;          // 123
    float cal_max;            // 124
    float cal_min;            // 128
    float slice_duration;     // 132
    float toffset;            // 136
    int32_t glmax;            // 140
    int32_t glmin;            // 144
    char descrip[80];         // 148
    char aux_file[24];        // 228
    int16_t qform_code;       // 252
    int16_t sform_code;       // 254
    float quatern_b;          // 256
    float quatern_c;          // 260
    float quatern_d;          // 264
    float qoffset_x;          // 268
    float qoffset_y;          // 272
    float qoffset_z;          // 276
    float srow_x[4];          // 280
    float srow_y[4];          // 296
    float srow_z[4];          // 312
    char intent_name[16];     // 328
    char magic[4];            // 344: "n+1\0" or "ni1\0"
};
#pragma pack(pop)

static_assert(sizeof(Nifti1Header) == 348, "NIfTI-1 header must be exactly 348 bytes");

constexpr int16_t DT_UINT8 = 2;
constexpr int16_t DT_INT16 = 4;
constexpr int16_t DT_INT32 = 8;
constexpr int16_t DT_FLOAT32 = 16;
constexpr int16_t DT_FLOAT64 = 64;
constexpr int16_t DT_UINT16 = 512;

template <typename T>
inline T byteSwap(T val) noexcept {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    std::array<uint8_t, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &val, sizeof(T));
    std::reverse(bytes.begin(), bytes.end());
    T out{};
    std::memcpy(&out, bytes.data(), sizeof(T));
    return out;
}

template <typename T>
inline T readScalar(const uint8_t* ptr, bool swap_endian) noexcept {
    T v{};
    std::memcpy(&v, ptr, sizeof(T));
    return swap_endian ? byteSwap(v) : v;
}

inline int16_t clampToInt16(double scaled) noexcept {
    if (!std::isfinite(scaled)) {
        return 0;
    }
    const double rounded = std::llround(scaled);
    if (rounded <= static_cast<double>(std::numeric_limits<int16_t>::min())) {
        return std::numeric_limits<int16_t>::min();
    }
    if (rounded >= static_cast<double>(std::numeric_limits<int16_t>::max())) {
        return std::numeric_limits<int16_t>::max();
    }
    return static_cast<int16_t>(rounded);
}

struct GzFileGuard {
    gzFile handle{nullptr};
    explicit GzFileGuard(gzFile f) noexcept : handle(f) {}
    ~GzFileGuard() {
        if (handle != nullptr) {
            gzclose(handle);
        }
    }
    GzFileGuard(const GzFileGuard&) = delete;
    GzFileGuard& operator=(const GzFileGuard&) = delete;
};

void readExact(gzFile file, void* dst, std::size_t total_bytes, const std::string& context) {
    auto* out = static_cast<uint8_t*>(dst);
    std::size_t offset = 0;
    while (offset < total_bytes) {
        const unsigned int chunk = static_cast<unsigned int>(
            std::min<std::size_t>(total_bytes - offset, 64u * 1024u * 1024u));
        const int n = gzread(file, out + offset, chunk);
        if (n <= 0) {
            int errnum = 0;
            const char* msg = gzerror(file, &errnum);
            throw std::runtime_error("NiftiLoader: failed reading " + context + " (" +
                                     (msg ? msg : "unexpected EOF") + ")");
        }
        offset += static_cast<std::size_t>(n);
    }
}

void swapHeaderEndianness(Nifti1Header& h) noexcept {
    h.sizeof_hdr = byteSwap(h.sizeof_hdr);
    h.extents = byteSwap(h.extents);
    h.session_error = byteSwap(h.session_error);
    for (int i = 0; i < 8; ++i) {
        h.dim[i] = byteSwap(h.dim[i]);
        h.pixdim[i] = byteSwap(h.pixdim[i]);
    }
    h.intent_p1 = byteSwap(h.intent_p1);
    h.intent_p2 = byteSwap(h.intent_p2);
    h.intent_p3 = byteSwap(h.intent_p3);
    h.intent_code = byteSwap(h.intent_code);
    h.datatype = byteSwap(h.datatype);
    h.bitpix = byteSwap(h.bitpix);
    h.slice_start = byteSwap(h.slice_start);
    h.vox_offset = byteSwap(h.vox_offset);
    h.scl_slope = byteSwap(h.scl_slope);
    h.scl_inter = byteSwap(h.scl_inter);
    h.slice_end = byteSwap(h.slice_end);
    h.cal_max = byteSwap(h.cal_max);
    h.cal_min = byteSwap(h.cal_min);
    h.slice_duration = byteSwap(h.slice_duration);
    h.toffset = byteSwap(h.toffset);
    h.glmax = byteSwap(h.glmax);
    h.glmin = byteSwap(h.glmin);
    h.qform_code = byteSwap(h.qform_code);
    h.sform_code = byteSwap(h.sform_code);
}

std::size_t bytesPerVoxel(int16_t datatype) {
    switch (datatype) {
        case DT_UINT8:
            return 1;
        case DT_INT16:
        case DT_UINT16:
            return 2;
        case DT_INT32:
        case DT_FLOAT32:
            return 4;
        case DT_FLOAT64:
            return 8;
        default:
            throw std::runtime_error("NiftiLoader: unsupported NIfTI-1 datatype code " +
                                     std::to_string(datatype));
    }
}

template <typename ScalarT>
void convertBuffer(const std::vector<uint8_t>& raw,
                   std::vector<int16_t>& out,
                   double slope,
                   double inter,
                   bool swap_endian) {
    const std::size_t count = out.size();
    for (std::size_t i = 0; i < count; ++i) {
        const ScalarT v = readScalar<ScalarT>(raw.data() + i * sizeof(ScalarT), swap_endian);
        out[i] = clampToInt16(static_cast<double>(v) * slope + inter);
    }
}

bool endsWithIgnoreCase(const std::string& str, const std::string& suffix) {
    if (str.size() < suffix.size()) return false;
    const std::size_t offset = str.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const char a = static_cast<char>(std::tolower(static_cast<unsigned char>(str[offset + i])));
        const char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[i])));
        if (a != b) return false;
    }
    return true;
}

}  // namespace

bool NiftiLoader::supports(const std::string& path) const {
    return endsWithIgnoreCase(path, ".nii.gz") || endsWithIgnoreCase(path, ".nii");
}

Volume3D NiftiLoader::load(const std::string& path) const {
    if (path.empty()) {
        throw std::invalid_argument("NiftiLoader: empty file path");
    }

    gzFile gz = gzopen(path.c_str(), "rb");
    if (gz == nullptr) {
        throw std::runtime_error("NiftiLoader: failed to open file: " + path);
    }
    GzFileGuard guard(gz);
    gzbuffer(gz, 128 * 1024);

    Nifti1Header hdr{};
    readExact(gz, &hdr, sizeof(Nifti1Header), "NIfTI-1 header in " + path);

    bool swap_endian = false;
    if (hdr.sizeof_hdr == 348) {
        swap_endian = false;
    } else if (byteSwap(hdr.sizeof_hdr) == 348) {
        swap_endian = true;
        swapHeaderEndianness(hdr);
    } else {
        throw std::runtime_error("NiftiLoader: invalid NIfTI-1 header size (not NIfTI-1): " + path);
    }

    if (std::strncmp(hdr.magic, "n+1", 3) != 0) {
        throw std::runtime_error("NiftiLoader: expected single-file NIfTI-1 magic 'n+1' in " + path);
    }

    if (hdr.dim[0] < 3 || hdr.dim[1] <= 0 || hdr.dim[2] <= 0 || hdr.dim[3] <= 0) {
        throw std::runtime_error("NiftiLoader: invalid 3D dimensions in " + path);
    }

    const std::array<int, 3> dims{
        static_cast<int>(hdr.dim[1]),
        static_cast<int>(hdr.dim[2]),
        static_cast<int>(hdr.dim[3]),
    };

    const float sx = (std::isfinite(hdr.pixdim[1]) && hdr.pixdim[1] > 0.0f) ? hdr.pixdim[1] : 1.0f;
    const float sy = (std::isfinite(hdr.pixdim[2]) && hdr.pixdim[2] > 0.0f) ? hdr.pixdim[2] : 1.0f;
    const float sz = (std::isfinite(hdr.pixdim[3]) && hdr.pixdim[3] > 0.0f) ? hdr.pixdim[3] : 1.0f;
    const std::array<float, 3> spacing_mm{sx, sy, sz};

    const std::size_t elem_size = bytesPerVoxel(hdr.datatype);
    const std::size_t voxel_count =
        static_cast<std::size_t>(dims[0]) *
        static_cast<std::size_t>(dims[1]) *
        static_cast<std::size_t>(dims[2]);
    const std::size_t data_bytes = voxel_count * elem_size;

    const std::size_t vox_offset =
        (std::isfinite(hdr.vox_offset) && hdr.vox_offset >= 348.0f)
            ? static_cast<std::size_t>(hdr.vox_offset)
            : 352u;

    if (vox_offset > sizeof(Nifti1Header)) {
        const std::size_t skip = vox_offset - sizeof(Nifti1Header);
        if (gzseek(gz, static_cast<z_off_t>(skip), SEEK_CUR) == -1) {
            std::vector<uint8_t> discard(skip);
            readExact(gz, discard.data(), skip, "padding before voxel offset");
        }
    }

    std::vector<uint8_t> raw(data_bytes);
    readExact(gz, raw.data(), data_bytes, "voxel payload in " + path);

    double slope = 1.0;
    if (std::isfinite(hdr.scl_slope) && hdr.scl_slope != 0.0f) {
        slope = static_cast<double>(hdr.scl_slope);
    }
    double inter = 0.0;
    if (std::isfinite(hdr.scl_inter)) {
        inter = static_cast<double>(hdr.scl_inter);
    }

    std::vector<int16_t> voxels(voxel_count);
    switch (hdr.datatype) {
        case DT_UINT8:
            convertBuffer<uint8_t>(raw, voxels, slope, inter, false);
            break;
        case DT_INT16:
            convertBuffer<int16_t>(raw, voxels, slope, inter, swap_endian);
            break;
        case DT_UINT16:
            convertBuffer<uint16_t>(raw, voxels, slope, inter, swap_endian);
            break;
        case DT_INT32:
            convertBuffer<int32_t>(raw, voxels, slope, inter, swap_endian);
            break;
        case DT_FLOAT32:
            convertBuffer<float>(raw, voxels, slope, inter, swap_endian);
            break;
        case DT_FLOAT64:
            convertBuffer<double>(raw, voxels, slope, inter, swap_endian);
            break;
        default:
            throw std::runtime_error("NiftiLoader: unhandled datatype");
    }

    return Volume3D(std::move(voxels), dims, spacing_mm, path);
}

}  // namespace medslice
