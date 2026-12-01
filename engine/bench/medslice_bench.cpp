#include "medslice/compute_engine.hpp"
#include "medslice/nifti_loader.hpp"
#include "medslice/png_writer.hpp"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace medslice;

namespace {

double getPeakRssMb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            if (iss >> kb) {
                return kb / 1024.0;
            }
        }
    }
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
}

std::string getCpuModel() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string name = line.substr(pos + 1);
                const auto first = name.find_first_not_of(" \t");
                return (first == std::string::npos) ? name : name.substr(first);
            }
        }
    }
    return "Linux x86_64/ARM64 CPU";
}

struct ThreadRow {
    int threads{1};
    double volume_wl_ms{0.0};
    double mpr_axial_ms{0.0};
    double mpr_sagittal_ms{0.0};
    double mpr_coronal_ms{0.0};
    double mip_axial_ms{0.0};
    double single_axial_ms{0.0};
};

struct VolumeBenchReport {
    std::string filename;
    std::array<int, 3> dims{0, 0, 0};
    std::array<float, 3> spacing_mm{1.0f, 1.0f, 1.0f};
    int16_t min_val{0};
    int16_t max_val{0};
    double load_ms{0.0};
    double volume_mb{0.0};
    double peak_rss_mb{0.0};
    std::vector<ThreadRow> rows;
};

template <typename Fn>
double measureBestOrMedianMs(Fn&& fn, int warmup, int runs) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    std::vector<double> times;
    times.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

VolumeBenchReport benchmarkVolume(const std::string& path,
                                  const std::string& verification_dir,
                                  bool export_pngs) {
    NiftiLoader loader;
    const auto load_t0 = std::chrono::steady_clock::now();
    Volume3D vol = loader.load(path);
    const auto load_t1 = std::chrono::steady_clock::now();

    VolumeBenchReport report;
    report.filename = fs::path(path).filename().string();
    report.dims = vol.dims();
    report.spacing_mm = vol.spacing_mm();
    report.min_val = vol.min_val();
    report.max_val = vol.max_val();
    report.load_ms = std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();
    report.volume_mb = static_cast<double>(vol.memory_bytes()) / (1024.0 * 1024.0);

    const float ww = vol.is_ct_likely() ? 400.0f : static_cast<float>(std::max(1, vol.max_val() - vol.min_val()));
    const float wl = vol.is_ct_likely() ? 40.0f : 0.5f * static_cast<float>(vol.max_val() + vol.min_val());

    const int max_t = ComputeEngine::maxThreads();
    std::vector<int> thread_counts{1};
    for (int t : {2, 4, 8, 16}) {
        if (t < max_t) {
            thread_counts.push_back(t);
        }
    }
    if (max_t > 1) {
        thread_counts.push_back(max_t);
    }

    const int mid_z = vol.nz() / 2;

    for (int t : thread_counts) {
        ThreadRow row;
        row.threads = t;

        row.volume_wl_ms = measureBestOrMedianMs(
            [&]() {
                auto r = ComputeEngine::applyWindowLevelVolume(vol, ww, wl, t);
                volatile uint8_t sink = r.voxels[0];
                (void)sink;
            },
            1, 5);

        row.mpr_axial_ms = measureBestOrMedianMs(
            [&]() { ComputeEngine::benchmarkFullMPR(vol, Plane::AXIAL, ww, wl, t); },
            1, 3);

        row.mpr_sagittal_ms = measureBestOrMedianMs(
            [&]() { ComputeEngine::benchmarkFullMPR(vol, Plane::SAGITTAL, ww, wl, t); },
            1, 3);

        row.mpr_coronal_ms = measureBestOrMedianMs(
            [&]() { ComputeEngine::benchmarkFullMPR(vol, Plane::CORONAL, ww, wl, t); },
            1, 3);

        row.mip_axial_ms = measureBestOrMedianMs(
            [&]() {
                auto r = ComputeEngine::computeMIP(vol, Plane::AXIAL, mid_z, 24, ww, wl, t);
                volatile uint8_t sink = r.pixels[0];
                (void)sink;
            },
            2, 9);

        row.single_axial_ms = measureBestOrMedianMs(
            [&]() {
                auto r = ComputeEngine::extractSlice(vol, Plane::AXIAL, mid_z, ww, wl, t);
                volatile uint8_t sink = r.pixels[0];
                (void)sink;
            },
            3, 15);

        report.rows.push_back(row);
    }

    if (export_pngs && !verification_dir.empty()) {
        fs::create_directories(verification_dir);

        const SliceResult axial = ComputeEngine::resampleIsotropic(
            ComputeEngine::extractSlice(vol, Plane::AXIAL, vol.nz() / 2, ww, wl));
        const SliceResult sagittal = ComputeEngine::resampleIsotropic(
            ComputeEngine::extractSlice(vol, Plane::SAGITTAL, vol.nx() / 2, ww, wl));
        const SliceResult coronal = ComputeEngine::resampleIsotropic(
            ComputeEngine::extractSlice(vol, Plane::CORONAL, vol.ny() / 2, ww, wl));

        writeGrayscalePng((fs::path(verification_dir) / "axial.png").string(),
                          axial.width, axial.height, axial.pixels);
        writeGrayscalePng((fs::path(verification_dir) / "sagittal.png").string(),
                          sagittal.width, sagittal.height, sagittal.pixels);
        writeGrayscalePng((fs::path(verification_dir) / "coronal.png").string(),
                          coronal.width, coronal.height, coronal.pixels);
    }

    report.peak_rss_mb = getPeakRssMb();
    return report;
}

void writeMarkdownReport(const std::string& md_path,
                         const std::string& cpu_model,
                         int max_threads,
                         const std::vector<VolumeBenchReport>& reports) {
    std::ofstream md(md_path);
    md << "# MedSlice3D C++17 / OpenMP Compute Benchmarks\n\n";
    md << "- **CPU:** " << cpu_model << "\n";
    md << "- **Hardware Threads Available:** " << max_threads << "\n";
    md << "- **Compiler Flags:** `-O3 -fopenmp` (C++17, Linux)\n";
    md << "- **Timer:** `std::chrono::steady_clock` (median of timed runs after warmup)\n\n";

    for (const auto& rep : reports) {
        const auto& base = rep.rows.front();
        const auto& best = rep.rows.back();
        const double vol_speedup = base.volume_wl_ms / std::max(1e-6, best.volume_wl_ms);
        const double sag_speedup = base.mpr_sagittal_ms / std::max(1e-6, best.mpr_sagittal_ms);
        const double cor_speedup = base.mpr_coronal_ms / std::max(1e-6, best.mpr_coronal_ms);
        const double mip_speedup = base.mip_axial_ms / std::max(1e-6, best.mip_axial_ms);

        md << "## Volume: `" << rep.filename << "`\n\n";
        md << "- **Dimensions:** `" << rep.dims[0] << " x " << rep.dims[1] << " x " << rep.dims[2]
           << "` (" << std::fixed << std::setprecision(2) << rep.volume_mb << " MB in `int16_t`)\n";
        md << "- **Voxel Spacing (mm):** `" << std::setprecision(3)
           << rep.spacing_mm[0] << " x " << rep.spacing_mm[1] << " x " << rep.spacing_mm[2] << "`\n";
        md << "- **Intensity Range:** `[" << rep.min_val << ", " << rep.max_val << "]`\n";
        md << "- **NIfTI-1 (`zlib`) Load Time:** `" << std::setprecision(2) << rep.load_ms << " ms`\n";
        md << "- **Peak RSS Memory:** `" << std::setprecision(2) << rep.peak_rss_mb << " MB`\n";
        md << "- **Peak Multi-Thread Speedup (1T vs " << best.threads << "T):** "
           << "**" << std::setprecision(2) << vol_speedup << "x** (Full-Vol WL), "
           << "**" << sag_speedup << "x** (Full Sagittal MPR), "
           << "**" << cor_speedup << "x** (Full Coronal MPR), "
           << "**" << mip_speedup << "x** (24-slice MIP)\n\n";

        md << "| Threads | Full-Vol WL (ms) | Speedup | Full Axial MPR (ms) | Full Sagittal MPR (ms) | Speedup (Sag) | Full Coronal MPR (ms) | 24-Slice MIP (ms) | Single Axial Slice (ms) |\n";
        md << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
        for (const auto& r : rep.rows) {
            const double sp_wl = base.volume_wl_ms / std::max(1e-6, r.volume_wl_ms);
            const double sp_sag = base.mpr_sagittal_ms / std::max(1e-6, r.mpr_sagittal_ms);
            md << "| " << r.threads
               << " | " << std::setprecision(2) << r.volume_wl_ms
               << " | " << std::setprecision(2) << sp_wl << "x"
               << " | " << std::setprecision(2) << r.mpr_axial_ms
               << " | " << std::setprecision(2) << r.mpr_sagittal_ms
               << " | " << std::setprecision(2) << sp_sag << "x"
               << " | " << std::setprecision(2) << r.mpr_coronal_ms
               << " | " << std::setprecision(3) << r.mip_axial_ms
               << " | " << std::setprecision(3) << r.single_axial_ms
               << " |\n";
        }
        md << "\n";
    }
}

void writeJsonReport(const std::string& json_path,
                     const std::string& cpu_model,
                     int max_threads,
                     const std::vector<VolumeBenchReport>& reports) {
    std::ofstream js(json_path);
    js << "{\n";
    js << "  \"cpu_model\": \"" << cpu_model << "\",\n";
    js << "  \"max_threads\": " << max_threads << ",\n";
    js << "  \"volumes\": [\n";
    for (std::size_t vi = 0; vi < reports.size(); ++vi) {
        const auto& rep = reports[vi];
        js << "    {\n";
        js << "      \"filename\": \"" << rep.filename << "\",\n";
        js << "      \"dims\": [" << rep.dims[0] << ", " << rep.dims[1] << ", " << rep.dims[2] << "],\n";
        js << "      \"spacing_mm\": [" << rep.spacing_mm[0] << ", " << rep.spacing_mm[1] << ", "
           << rep.spacing_mm[2] << "],\n";
        js << "      \"min_val\": " << rep.min_val << ",\n";
        js << "      \"max_val\": " << rep.max_val << ",\n";
        js << "      \"load_ms\": " << rep.load_ms << ",\n";
        js << "      \"volume_mb\": " << rep.volume_mb << ",\n";
        js << "      \"peak_rss_mb\": " << rep.peak_rss_mb << ",\n";
        js << "      \"thread_scaling\": [\n";
        for (std::size_t ri = 0; ri < rep.rows.size(); ++ri) {
            const auto& r = rep.rows[ri];
            js << "        {\"threads\": " << r.threads
               << ", \"volume_wl_ms\": " << r.volume_wl_ms
               << ", \"mpr_axial_ms\": " << r.mpr_axial_ms
               << ", \"mpr_sagittal_ms\": " << r.mpr_sagittal_ms
               << ", \"mpr_coronal_ms\": " << r.mpr_coronal_ms
               << ", \"mip_axial_ms\": " << r.mip_axial_ms
               << ", \"single_axial_ms\": " << r.single_axial_ms << "}"
               << (ri + 1 < rep.rows.size() ? "," : "") << "\n";
        }
        js << "      ]\n";
        js << "    }" << (vi + 1 < reports.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: medslice_bench <primary.nii.gz> <benchmarks_dir> [secondary.nii.gz...]\n";
        return 1;
    }

    const std::string primary_scan = argv[1];
    const fs::path bench_dir = argv[2];
    const fs::path verif_dir = bench_dir / "verification";
    fs::create_directories(bench_dir);
    fs::create_directories(verif_dir);

    std::vector<VolumeBenchReport> reports;
    reports.push_back(benchmarkVolume(primary_scan, verif_dir.string(), true));
    for (int i = 3; i < argc; ++i) {
        if (fs::exists(argv[i])) {
            reports.push_back(benchmarkVolume(argv[i], "", false));
        }
    }

    const std::string cpu_model = getCpuModel();
    const int max_t = ComputeEngine::maxThreads();

    const fs::path md_path = bench_dir / "cpp_benchmarks.md";
    const fs::path json_path = bench_dir / "cpp_benchmarks.json";
    writeMarkdownReport(md_path.string(), cpu_model, max_t, reports);
    writeJsonReport(json_path.string(), cpu_model, max_t, reports);

    std::cout << "Wrote " << md_path << " and " << json_path << "\n";
    std::cout << "Verification PNGs saved to " << verif_dir << "\n";
    return 0;
}
