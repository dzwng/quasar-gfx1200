cmake_minimum_required(VERSION 3.25)

# quasar-gfx1200: lossless C++/HIP engine for Qwen4-35B-A3B-UNCENSORED-NVFP4 on RX 9060 XT (gfx1200).
# Build: scripts/build.sh   (cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build)
# Every translation unit is compiled by hipcc so host code can use the HIP runtime directly.
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER hipcc)
endif()

project(quasar_gfx1200 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(QUASAR_GPU_ARCH "gfx1200" CACHE STRING "AMDGPU offload target")
# Numerics contract: no -ffast-math (IEEE expf/sqrtf, denormals kept). -O3 only.
set(QUASAR_FLAGS -O3 -Wall -Wno-unused-result -Wno-unused-function)
set(QUASAR_HIP_FLAGS -x hip --offload-arch=${QUASAR_GPU_ARCH})

# Host-only loader pieces (safetensors mmap, expert record packer, PLE hash + io_uring reader)
add_library(quasar_host STATIC src/safetensors.cpp src/expert_pack.cpp src/ple.cpp)
target_compile_options(quasar_host PRIVATE ${QUASAR_FLAGS})
target_include_directories(quasar_host PUBLIC src)
find_package(hip QUIET)
if(hip_FOUND)
  target_link_libraries(quasar_host PUBLIC hip::host)
endif()

set(QUASAR_KERNEL_SRCS src/kernels.hip)
set_source_files_properties(${QUASAR_KERNEL_SRCS} PROPERTIES LANGUAGE CXX)
add_library(quasar_kernels STATIC ${QUASAR_KERNEL_SRCS})
target_compile_options(quasar_kernels PRIVATE ${QUASAR_FLAGS} ${QUASAR_HIP_FLAGS})
target_include_directories(quasar_kernels PUBLIC src)

add_library(quasar_core STATIC src/engine.cpp)
target_compile_options(quasar_core PRIVATE ${QUASAR_FLAGS} ${QUASAR_HIP_FLAGS})
target_link_libraries(quasar_core PUBLIC quasar_kernels quasar_host)

add_executable(quasar src/main.cpp)
target_compile_options(quasar PRIVATE ${QUASAR_FLAGS} ${QUASAR_HIP_FLAGS})
target_link_libraries(quasar PRIVATE quasar_core)
target_link_options(quasar PRIVATE --offload-arch=${QUASAR_GPU_ARCH})

# Host-only loader / PLE / packer checks (compared against Python by ref/test_host.py)
add_executable(hosttest tests/hosttest.cpp)
target_compile_options(hosttest PRIVATE ${QUASAR_FLAGS})
target_link_libraries(hosttest PRIVATE quasar_host)

# GPU kernel test: indexer top-512 block selection with exact ties (checked by ref/test_select.py)
add_executable(select_test tests/select_test.cpp)
target_compile_options(select_test PRIVATE ${QUASAR_FLAGS} ${QUASAR_HIP_FLAGS})
target_link_libraries(select_test PRIVATE quasar_kernels)
target_link_options(select_test PRIVATE --offload-arch=${QUASAR_GPU_ARCH})
