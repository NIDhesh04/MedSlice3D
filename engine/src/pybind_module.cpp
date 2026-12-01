#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "medslice/compute_engine.hpp"
#include "medslice/nifti_loader.hpp"
#include "medslice/volume.hpp"

#include <cstring>

namespace py = pybind11;
using namespace medslice;

PYBIND11_MODULE(_medslice_core, m) {
    m.doc() = "MedSlice3D native C++17 / OpenMP medical imaging compute engine";

    py::enum_<Plane>(m, "Plane")
        .value("AXIAL", Plane::AXIAL)
        .value("SAGITTAL", Plane::SAGITTAL)
        .value("CORONAL", Plane::CORONAL)
        .export_values();

    py::class_<Volume3D>(m, "Volume3D")
        .def_property_readonly("dims", &Volume3D::dims)
        .def_property_readonly("nx", &Volume3D::nx)
        .def_property_readonly("ny", &Volume3D::ny)
        .def_property_readonly("nz", &Volume3D::nz)
        .def_property_readonly("spacing_mm", &Volume3D::spacing_mm)
        .def_property_readonly("min_val", &Volume3D::min_val)
        .def_property_readonly("max_val", &Volume3D::max_val)
        .def_property_readonly("is_ct_likely", &Volume3D::is_ct_likely)
        .def_property_readonly("memory_bytes", &Volume3D::memory_bytes)
        .def_property_readonly("voxel_count", &Volume3D::voxel_count)
        .def_property_readonly("source_path", &Volume3D::source_path)
        .def("at", &Volume3D::at);

    py::class_<NiftiLoader>(m, "NiftiLoader")
        .def(py::init<>())
        .def("supports", &NiftiLoader::supports)
        .def("load", &NiftiLoader::load, py::call_guard<py::gil_scoped_release>());

    py::class_<SliceResult>(m, "SliceResult")
        .def_readonly("width", &SliceResult::width)
        .def_readonly("height", &SliceResult::height)
        .def_readonly("spacing_x", &SliceResult::spacing_x)
        .def_readonly("spacing_y", &SliceResult::spacing_y)
        .def_readonly("compute_ms", &SliceResult::compute_ms)
        .def("pixels_bytes", [](const SliceResult& self) {
            return py::bytes(reinterpret_cast<const char*>(self.pixels.data()),
                             self.pixels.size());
        })
        .def("to_numpy", [](const SliceResult& self) {
            py::array_t<uint8_t> arr({self.height, self.width});
            if (!self.pixels.empty()) {
                std::memcpy(arr.mutable_data(), self.pixels.data(), self.pixels.size());
            }
            return arr;
        });

    py::class_<RawSliceResult>(m, "RawSliceResult")
        .def_readonly("width", &RawSliceResult::width)
        .def_readonly("height", &RawSliceResult::height)
        .def_readonly("spacing_x", &RawSliceResult::spacing_x)
        .def_readonly("spacing_y", &RawSliceResult::spacing_y)
        .def("to_numpy", [](const RawSliceResult& self) {
            py::array_t<int16_t> arr({self.height, self.width});
            if (!self.voxels.empty()) {
                std::memcpy(arr.mutable_data(),
                            self.voxels.data(),
                            self.voxels.size() * sizeof(int16_t));
            }
            return arr;
        });

    py::class_<IsosurfaceResult>(m, "IsosurfaceResult")
        .def_readonly("point_count", &IsosurfaceResult::point_count)
        .def_readonly("compute_ms", &IsosurfaceResult::compute_ms)
        .def("points_bytes", [](const IsosurfaceResult& self) {
            return py::bytes(reinterpret_cast<const char*>(self.points_xyz.data()),
                             self.points_xyz.size() * sizeof(float));
        });

    py::class_<ComputeEngine>(m, "ComputeEngine")
        .def_static("max_threads", &ComputeEngine::maxThreads)
        .def_static("extract_slice",
                    &ComputeEngine::extractSlice,
                    py::arg("vol"),
                    py::arg("plane"),
                    py::arg("index"),
                    py::arg("ww"),
                    py::arg("wl"),
                    py::arg("num_threads") = 0,
                    py::call_guard<py::gil_scoped_release>())
        .def_static("extract_raw_slice",
                    &ComputeEngine::extractRawSlice,
                    py::arg("vol"),
                    py::arg("plane"),
                    py::arg("index"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("compute_mip",
                    &ComputeEngine::computeMIP,
                    py::arg("vol"),
                    py::arg("plane"),
                    py::arg("center_index"),
                    py::arg("slab_thickness"),
                    py::arg("ww"),
                    py::arg("wl"),
                    py::arg("num_threads") = 0,
                    py::call_guard<py::gil_scoped_release>())
        .def_static("extract_isosurface_points",
                    &ComputeEngine::extractIsosurfacePoints,
                    py::arg("vol"),
                    py::arg("threshold"),
                    py::arg("stride") = 2,
                    py::arg("max_points") = 60000,
                    py::arg("num_threads") = 0,
                    py::call_guard<py::gil_scoped_release>());
}
