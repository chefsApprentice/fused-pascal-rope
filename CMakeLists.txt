cmake_minimum_required(VERSION 3.18)
project(fusedrope LANGUAGES CUDA CXX)

set(CMAKE_CUDA_ARCHITECTURES 61)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Diagnostics for our code, on the host C++ pass. nvcc hard-rejects most of
# these on .cu files and CUDA's own headers are noisy under them, so .cu gets
# nvcc's default diagnostics; -Xcompiler -Wall is what nvcc can carry.
add_library(fusedrope_warnings INTERFACE)
target_compile_options(fusedrope_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CXX>:-Wshadow>
    $<$<COMPILE_LANGUAGE:CXX>:-Wconversion>
    $<$<COMPILE_LANGUAGE:CXX>:-Wsign-conversion>
    $<$<COMPILE_LANGUAGE:CXX>:-Wnull-dereference>
    $<$<COMPILE_LANGUAGE:CXX>:-Wdouble-promotion>
    $<$<COMPILE_LANGUAGE:CXX>:-Wformat=2>
)

# opt-in: clang-tidy drives the checks in .clang-tidy (identifier length etc.)
option(ENABLE_CLANG_TIDY "Run clang-tidy over the sources" OFF)

find_package(CUDAToolkit REQUIRED)

# One target for every variant (the fused kernel included).
add_library(fusedrope STATIC
    src/fused.cu
    src/naive.cu
    src/rope.cu
    src/unfused.cu
    src/persistent.cu
)
target_include_directories(fusedrope PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(fusedrope PUBLIC CUDA::cudart fusedrope_warnings)

# src/main.cpp is the whole entry point: it picks the variants by name
# (./build/fusedrope_demo naive unfused fused) and diffs each against the CPU.
add_executable(fusedrope_demo src/main.cpp)
target_link_libraries(fusedrope_demo PRIVATE fusedrope)

# Tests: ctest runs these against a real device. variants_test is the end-to-end
# math check (all variants vs the CPU oracle); rope_test covers the table builder
# in isolation; demo_test drives the shipped binary via argv selection.
enable_testing()
add_executable(variants_test tests/variants_test.cpp)
target_link_libraries(variants_test PRIVATE fusedrope)
add_test(NAME variants COMMAND variants_test)

add_executable(rope_test tests/rope_test.cpp)
target_link_libraries(rope_test PRIVATE fusedrope)
add_test(NAME rope COMMAND rope_test)

add_executable(demo_test tests/demo_test.cpp)
add_test(NAME demo COMMAND demo_test)
set_tests_properties(demo PROPERTIES ENVIRONMENT "FUSEDROPE_DEMO=$<TARGET_FILE:fusedrope_demo>")
