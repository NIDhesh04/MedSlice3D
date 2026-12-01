#include <gtest/gtest.h>

#include "medslice/compute_engine.hpp"
#include "medslice/nifti_loader.hpp"
#include "medslice/png_writer.hpp"
#include "medslice/volume.hpp"
#include "medslice/volume_loader.hpp"

#include <zlib.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace medslice;

#pragma pack(push, 1)
struct TestNiftiHeader {
    int32_t sizeof_hdr;
    char data_type[10];
    char db_name[18];
    int32_t extents;
    int16_t session_error;
    char regular;
    char dim_info;
    int16_t dim[8];
    float intent_p1;
    float intent_p2;
    float intent_p3;
    int16_t intent_code;
    int16_t datatype;
    int16_t bitpix;
    int16_t slice_start;
    float pixdim[8];
    float vox_offset;
    float scl_slope;
    float scl_inter;
    int16_t slice_end;
    char slice_code;
    char xyzt_units;
    float cal_max;
    float cal_min;
    float slice_duration;
    float toffset;
    int32_t glmax;
    int32_t glmin;
    char descrip[80];
    char aux_file[24];
    int16_t qform_code;
    int16_t sform_code;
    float quatern_b;
    float quatern_c;
    float quatern_d;
    float qoffset_x;
    float qoffset_y;
    float qoffset_z;
    float srow_x[4];
    float srow_y[4];
    float srow_z[4];
    char intent_name[16];
    char magic[4];
};
#pragma pack(pop)

static_assert(sizeof(TestNiftiHeader) == 348, "NIfTI header must be 348 bytes");

std::string writeSyntheticNiftiGz(const std::string& path,
                                  int nx,
                                  int ny,
                                  int nz,
                                  std::array<float, 3> spacing,
                                  float slope,
                                  float inter,
                                  const std::vector<int16_t>& data) {
    TestNiftiHeader hdr{};
    hdr.sizeof_hdr = 348;
    hdr.dim[0] = 3;
    hdr.dim[1] = static_cast<int16_t>(nx);
    hdr.dim[2] = static_cast<int16_t>(ny);
    hdr.dim[3] = static_cast<int16_t>(nz);
    hdr.datatype = 4;  // INT16
    hdr.bitpix = 16;
    hdr.pixdim[0] = 1.0f;
    hdr.pixdim[1] = spacing[0];
    hdr.pixdim[2] = spacing[1];
    hdr.pixdim[3] = spacing[2];
    hdr.vox_offset = 352.0f;
    hdr.scl_slope = slope;
    hdr.scl_inter = inter;
    std::memcpy(hdr.magic, "n+1\0", 4);

    gzFile gz = gzopen(path.c_str(), "wb");
    if (!gz) throw std::runtime_error("Failed to open synthetic nii.gz for writing");
    gzwrite(gz, &hdr, sizeof(hdr));
    const uint8_t pad[4] = {0, 0, 0, 0};
    gzwrite(gz, pad, sizeof(pad));
    gzwrite(gz, data.data(), static_cast<unsigned int>(data.size() * sizeof(int16_t)));
    gzclose(gz);
    return path;
}

Volume3D makeDeterministicPhantom(int nx = 16, int ny = 12, int nz = 10) {
    std::vector<int16_t> vox(static_cast<std::size_t>(nx) * ny * nz, -1000);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const std::size_t idx =
                    static_cast<std::size_t>(z) * nx * ny + static_cast<std::size_t>(y) * nx + x;
                // Distinct deterministic pattern plus high-intensity core box
                int16_t val = static_cast<int16_t>(-500 + x * 20 + y * 30 + z * 40);
                if (x >= 4 && x <= 11 && y >= 3 && y <= 8 && z >= 2 && z <= 7) {
                    val = static_cast<int16_t>(400 + z * 50);
                }
                vox[idx] = val;
            }
        }
    }
    return Volume3D(std::move(vox), {nx, ny, nz}, {0.75f, 0.75f, 2.0f}, "synthetic_phantom");
}

TEST(Volume3DTest, MoveSemanticsAndBounds) {
    Volume3D v1 = makeDeterministicPhantom(8, 6, 4);
    EXPECT_EQ(v1.nx(), 8);
    EXPECT_EQ(v1.ny(), 6);
    EXPECT_EQ(v1.nz(), 4);
    EXPECT_TRUE(v1.is_ct_likely());
    EXPECT_EQ(v1.memory_bytes(), 8u * 6u * 4u * sizeof(int16_t));

    Volume3D v2 = std::move(v1);
    EXPECT_EQ(v2.nx(), 8);
    EXPECT_TRUE(v1.empty());
}

TEST(LoaderTest, NiftiGzRoundTripWithSlopeIntercept) {
    const int nx = 16, ny = 12, nz = 10;
    std::vector<int16_t> raw(static_cast<std::size_t>(nx) * ny * nz, 0);
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                raw[static_cast<std::size_t>(z) * nx * ny + y * nx + x] =
                    static_cast<int16_t>(x + y * 2 + z * 3);
            }
        }
    }
    const std::string tmp_path = "/tmp/medslice_unit_phantom.nii.gz";
    writeSyntheticNiftiGz(tmp_path, nx, ny, nz, {0.5f, 0.5f, 1.5f}, 2.0f, -1000.0f, raw);

    NiftiLoader loader;
    EXPECT_TRUE(loader.supports(tmp_path));
    EXPECT_FALSE(loader.supports("/tmp/test.dcm"));

    Volume3D vol = loader.load(tmp_path);
    EXPECT_EQ(vol.nx(), nx);
    EXPECT_EQ(vol.ny(), ny);
    EXPECT_EQ(vol.nz(), nz);
    EXPECT_FLOAT_EQ(vol.sx(), 0.5f);
    EXPECT_FLOAT_EQ(vol.sy(), 0.5f);
    EXPECT_FLOAT_EQ(vol.sz(), 1.5f);
    EXPECT_EQ(vol.at(0, 0, 0), -1000);
    EXPECT_EQ(vol.at(3, 2, 1), static_cast<int16_t>((3 + 4 + 3) * 2 - 1000));

    std::remove(tmp_path.c_str());
}

TEST(LoaderTest, DicomStubThrowsCleanly) {
    DicomLoader dicom;
    EXPECT_TRUE(dicom.supports("slice001.dcm"));
    EXPECT_THROW(dicom.load("slice001.dcm"), std::runtime_error);
}

TEST(ComputeEngineTest, WindowLevelBoundaryMath) {
    // WW=400, WL=40 -> range [-160, 240]
    EXPECT_EQ(ComputeEngine::windowLevelVoxel(-1000, 400.0f, 40.0f), 0);
    EXPECT_EQ(ComputeEngine::windowLevelVoxel(-160, 400.0f, 40.0f), 0);
    EXPECT_EQ(ComputeEngine::windowLevelVoxel(40, 400.0f, 40.0f), 128);
    EXPECT_EQ(ComputeEngine::windowLevelVoxel(240, 400.0f, 40.0f), 255);
    EXPECT_EQ(ComputeEngine::windowLevelVoxel(1500, 400.0f, 40.0f), 255);
}

TEST(ComputeEngineTest, OrthogonalSlicingAndThreadEquivalence) {
    Volume3D vol = makeDeterministicPhantom(16, 12, 10);

    for (Plane p : {Plane::AXIAL, Plane::SAGITTAL, Plane::CORONAL}) {
        const SliceResult s1 = ComputeEngine::extractSlice(vol, p, 4, 1000.0f, 0.0f, 1);
        const SliceResult sn = ComputeEngine::extractSlice(vol, p, 4, 1000.0f, 0.0f, 4);
        EXPECT_EQ(s1.width, sn.width);
        EXPECT_EQ(s1.height, sn.height);
        EXPECT_EQ(s1.pixels, sn.pixels);
    }

    const RawSliceResult axial_raw = ComputeEngine::extractRawSlice(vol, Plane::AXIAL, 5);
    EXPECT_EQ(axial_raw.width, 16);
    EXPECT_EQ(axial_raw.height, 12);
    EXPECT_FLOAT_EQ(axial_raw.spacing_x, 0.75f);
    EXPECT_FLOAT_EQ(axial_raw.spacing_y, 0.75f);
    // Row 0 maps to y = ny - 1 = 11
    EXPECT_EQ(axial_raw.voxels[0], vol.at(0, 11, 5));

    const RawSliceResult sag_raw = ComputeEngine::extractRawSlice(vol, Plane::SAGITTAL, 6);
    EXPECT_EQ(sag_raw.width, 12);
    EXPECT_EQ(sag_raw.height, 10);
    EXPECT_FLOAT_EQ(sag_raw.spacing_x, 0.75f);
    EXPECT_FLOAT_EQ(sag_raw.spacing_y, 2.0f);
    // Row 0 maps to z = nz - 1 = 9
    EXPECT_EQ(sag_raw.voxels[0], vol.at(6, 0, 9));
}

TEST(ComputeEngineTest, MipSlabTakesMaximumIntensity) {
    std::vector<int16_t> vox(8 * 8 * 8, 0);
    // Set one bright voxel at (x=3, y=5, z=6)
    vox[6 * 64 + 5 * 8 + 3] = 500;
    Volume3D vol(std::move(vox), {8, 8, 8}, {1.0f, 1.0f, 1.0f});

    // Axial slab centered at z=4 with slab=5 covers z=[2..6], which must capture z=6
    const SliceResult mip1 = ComputeEngine::computeMIP(vol, Plane::AXIAL, 4, 5, 500.0f, 250.0f, 1);
    const SliceResult mip4 = ComputeEngine::computeMIP(vol, Plane::AXIAL, 4, 5, 500.0f, 250.0f, 4);
    EXPECT_EQ(mip1.pixels, mip4.pixels);

    // Row for y=5 is ny-1-5 = 2; col=3
    EXPECT_EQ(mip1.pixels[2 * 8 + 3], 255);
    EXPECT_EQ(mip1.pixels[0], 0);
}

TEST(ComputeEngineTest, IsosurfaceAndPngWriter) {
    Volume3D vol = makeDeterministicPhantom(16, 12, 10);
    const IsosurfaceResult iso = ComputeEngine::extractIsosurfacePoints(vol, 300, 1, 5000, 2);
    EXPECT_GT(iso.point_count, 0);
    EXPECT_EQ(iso.points_xyz.size(), static_cast<std::size_t>(iso.point_count) * 3);

    const SliceResult axial = ComputeEngine::extractSlice(vol, Plane::AXIAL, 5, 1000.0f, 0.0f, 2);
    const std::string png_path = "/tmp/medslice_unit_test.png";
    writeGrayscalePng(png_path, axial.width, axial.height, axial.pixels);
    EXPECT_TRUE(std::filesystem::exists(png_path));
    EXPECT_GT(std::filesystem::file_size(png_path), 20u);
    std::remove(png_path.c_str());
}

}  // namespace
