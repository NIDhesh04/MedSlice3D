cmake_minimum_required(VERSION 3.16)
project(medslice_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS "Build GoogleTest unit tests" ON)
option(BUILD_PYTHON_BINDINGS "Build pybind11 Python module" OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ZLIB REQUIRED)
find_package(OpenMP REQUIRED)

add_library(medslice_core STATIC
    src/volume.cpp
    src/nifti_loader.cpp
    src/compute_engine.cpp
    src/png_writer.cpp
)

target_include_directories(medslice_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(medslice_core
    PRIVATE
        -O3
        -Wall
        -Wextra
        -fPIC
)

target_link_libraries(medslice_core
    PUBLIC
        ZLIB::ZLIB
        OpenMP::OpenMP_CXX
)

add_executable(medslice_bench
    bench/medslice_bench.cpp
)
target_compile_options(medslice_bench PRIVATE -O3 -Wall -Wextra)
target_link_libraries(medslice_bench PRIVATE medslice_core)

if(BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    add_executable(medslice_tests
        tests/test_engine.cpp
    )
    target_compile_options(medslice_tests PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(medslice_tests
        PRIVATE
            medslice_core
            GTest::gtest
            GTest::gtest_main
    )
    include(GoogleTest)
    gtest_discover_tests(medslice_tests)
endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_medslice_core
        src/pybind_module.cpp
    )
    target_compile_options(_medslice_core PRIVATE -O3 -Wall -Wextra)
    target_link_libraries(_medslice_core PRIVATE medslice_core)
endif()
