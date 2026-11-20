cmake_minimum_required(VERSION 3.20)

project(leaf LANGUAGES CXX)

option(LEAF_CUDA "Enable the CUDA backend" ON)
option(LEAF_SERVER "Build leaf-server" ON)
option(LEAF_TESTS "Build the test executables" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-math-errno>
    $<$<COMPILE_LANGUAGE:CXX>:-fno-trapping-math>
)

if(LEAF_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
        find_package(CUDAToolkit REQUIRED)
        message(STATUS "CUDA backend enabled: ${CMAKE_CUDA_COMPILER}")
    else()
        message(STATUS "CUDA compiler not found, building CPU-only")
        set(LEAF_CUDA OFF)
    endif()
endif()

set(LEAF_SOURCES
    src/os/hw.cpp
    src/os/oom.cpp
    src/os/sched.cpp
    src/format/gguf.cpp
    src/format/model.cpp
    src/format/unicode.cpp
    src/format/vocab.cpp
    src/quant/dot.cpp
    src/quant/f16c.cpp
    src/quant/quant.cpp
    src/memory/expert_cache.cpp
    src/engine/engine.cpp
    src/engine/layer_attn.cpp
    src/engine/layer_gdn.cpp
    src/engine/layer_moe.cpp
    src/engine/ops.cpp
    src/engine/prefill.cpp
)

if(LEAF_CUDA)
    list(APPEND LEAF_SOURCES
        src/cuda/cuda_ctx.cpp
        src/cuda/attn_flash.cu
        src/cuda/dequant.cu
        src/cuda/fused_ops.cu
    )
endif()

add_library(leaf_core STATIC ${LEAF_SOURCES})

set_source_files_properties(src/quant/f16c.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c;-mfma;-ffp-contract=off")

target_include_directories(leaf_core PUBLIC src)
target_link_libraries(leaf_core PUBLIC pthread)

if(LEAF_CUDA)
    target_compile_definitions(leaf_core PUBLIC LEAF_CUDA=1)
    target_link_libraries(leaf_core PUBLIC CUDA::cublas CUDA::cudart)
endif()

add_executable(leaf src/apps/cli_main.cpp)
target_link_libraries(leaf PRIVATE leaf_core)

add_executable(leaf-bench src/apps/bench_main.cpp)
target_link_libraries(leaf-bench PRIVATE leaf_core)

if(LEAF_SERVER)
    add_executable(leaf-server src/apps/server_main.cpp)
    target_link_libraries(leaf-server PRIVATE leaf_core)
endif()

if(LEAF_TESTS)
    enable_testing()

    add_executable(test_token tests/test_token.cpp)
    target_link_libraries(test_token PRIVATE leaf_core)
    add_test(NAME token COMMAND test_token ${CMAKE_SOURCE_DIR}/../model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf)

    add_executable(test_model tests/test_model.cpp)
    target_link_libraries(test_model PRIVATE leaf_core)
    add_test(NAME model COMMAND test_model ${CMAKE_SOURCE_DIR}/../model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf)

    add_executable(test_engine tests/test_engine.cpp)
    target_link_libraries(test_engine PRIVATE leaf_core)
    add_test(NAME engine COMMAND test_engine ${CMAKE_SOURCE_DIR}/../model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf)

    add_executable(test_cuda tests/test_cuda.cpp)
    target_link_libraries(test_cuda PRIVATE leaf_core)
    add_test(NAME cuda COMMAND test_cuda)
endif()

message(STATUS "leaf build type: ${CMAKE_BUILD_TYPE}")
