# ────────────────────────────────────────────────────────────────────────────
# Yolah, the graphical application (SDL3).
#
#   cmake -S app -B app/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build app/build -j
#   ./app/build/yolah_app            (run from anywhere: assets are found next
#                                     to the executable or in app/assets)
#
# One source file (yolah_app.cpp), plus the engine and the AI players of the
# repository (game/, player/, nnue/, misc/...), compiled into a static library.
#
# SDL3: an installed SDL3 is used if CMake finds it (default hint ~/opt/SDL3,
# or -DCMAKE_PREFIX_PATH=...); otherwise it is downloaded and compiled
# (-DYOLAH_FETCH_SDL3=ON forces this).
# Images and fonts: stb_image, stb_image_write, stb_truetype (third_party/,
# single headers, public domain). No other library.
#
# Options:
#   -DYOLAH_APP_TORCH=ON   (default) libtorch backend for the ResNet players
#                          (MCTS ResNet, AlphaZero) on the GPU. libtorch is
#                          looked for in -DCMAKE_PREFIX_PATH, then in the torch
#                          package of ~/env (pip install torch); if it is not
#                          found, the build goes on without it and these players
#                          use the CPU backend (the .bin weights of
#                          nnue/resnet_export.py), much slower.
#   -DYOLAH_APP_TORCH=OFF  never use libtorch.
#   -DYOLAH_APP_ONNX=ON    (default) without libtorch, ONNX Runtime (downloaded)
#                          runs these networks: CoreML on macOS, the CPU
#                          elsewhere, or CUDA with -DYOLAH_ONNX_CUDA=ON. Their
#                          .onnx weights: nnue/resnet_export.py --onnx.
# ────────────────────────────────────────────────────────────────────────────
cmake_minimum_required(VERSION 3.20)
project(YolahApp CXX C)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(YOLAH_APP_TORCH "libtorch (GPU) backend for the ResNet players" ON)
option(YOLAH_APP_ONNX "ONNX Runtime backend for the ResNet players, when libtorch is not used" ON)
option(YOLAH_ONNX_CUDA "ONNX Runtime with CUDA 13 (Linux, Windows; a large download)" OFF)
option(YOLAH_OPENVINO "Intel's OpenVINO and drivers (Arc GPUs, NPUs) next to the executable: Linux x86-64, a 250 MB download" OFF)
option(YOLAH_FETCH_SDL3 "Download and build SDL3 instead of using an installed one" OFF)
option(YOLAH_PORTABLE "A binary for other machines: no -march=native (x86: AVX2, FMA, BMI2)" OFF)
set(YOLAH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "The Yolah repository (engine and AI sources)")

# Windows: clang-cl (the "C++ Clang tools for Windows" of Visual Studio), not cl: the engine uses
# the builtins of GCC and clang. Built from the "x64 Native Tools" prompt, with vcpkg's Boost.
if(WIN32)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "On Windows, build with clang-cl: -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl")
    endif()
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00 _USE_MATH_DEFINES
        _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
    # OpenMP: LLVM's own library. Otherwise find_package takes the libomp.lib of Visual Studio's
    # folders, whose libomp140.x86_64.dll may not be redistributed.
    get_filename_component(YOLAH_LLVM_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_library(OpenMP_libomp_LIBRARY NAMES libomp PATHS "${YOLAH_LLVM_BIN}/../lib" NO_DEFAULT_PATH REQUIRED)
    find_file(YOLAH_OMP_DLL NAMES libomp.dll PATHS "${YOLAH_LLVM_BIN}" NO_DEFAULT_PATH REQUIRED)
endif()

# ── SDL3 ────────────────────────────────────────────────────────────────────
if(NOT YOLAH_FETCH_SDL3)
    find_package(SDL3 CONFIG QUIET HINTS "$ENV{HOME}/opt/SDL3")
endif()
if(NOT SDL3_FOUND)
    message(STATUS "SDL3 not found: downloading and building it")
    include(FetchContent)
    FetchContent_Declare(SDL3
        GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
        GIT_TAG release-3.2.30
        GIT_SHALLOW TRUE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(SDL3)
endif()

# ── the engine and the AI players ───────────────────────────────────────────
# macOS: Apple clang has no OpenMP of its own, libomp comes from Homebrew.
if(APPLE AND NOT OpenMP_ROOT)
    find_program(BREW brew)
    if(BREW)
        execute_process(COMMAND ${BREW} --prefix libomp OUTPUT_VARIABLE OpenMP_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
endif()
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED)   # headers only (asio, beast)
find_package(Threads REQUIRED)
find_package(TBB QUIET)

# libtorch: TorchConfig.cmake of a CUDA libtorch probes the GPUs by compiling a
# CUDA test project unless it is given the architectures (8.6 = RTX 30xx,
# 8.9 = RTX 40xx, 7.5 = RTX 20xx).
set(YOLAH_TORCH_FOUND OFF)
if(YOLAH_APP_TORCH)
    if(NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT TORCH_CUDA_ARCH_LIST)
        set(TORCH_CUDA_ARCH_LIST "8.6" CACHE STRING "CUDA architectures for the libtorch probe")
    endif()
    file(GLOB _pip_torch "$ENV{HOME}/env/lib/python3*/site-packages/torch")
    list(APPEND CMAKE_PREFIX_PATH ${_pip_torch})
    find_package(Torch QUIET)
    if(Torch_FOUND)
        set(YOLAH_TORCH_FOUND ON)
        message(STATUS "libtorch: ${TORCH_INSTALL_PREFIX} (ResNet players on the GPU)")
    else()
        message(WARNING "libtorch not found: the ResNet players will run on the CPU (set CMAKE_PREFIX_PATH to a libtorch, or -DYOLAH_APP_TORCH=OFF)")
    endif()
endif()

# ONNX Runtime: the official binaries.
set(YOLAH_ONNX_FOUND OFF)
if(YOLAH_APP_ONNX AND NOT YOLAH_TORCH_FOUND)
    set(_ort_version 1.32.0)
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
        set(_ort osx-arm64-${_ort_version}.tgz)
        set(_ort_sha 8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043)
    elseif(WIN32 AND YOLAH_ONNX_CUDA)
        set(_ort win-x64-gpu_cuda13-${_ort_version}.zip)
        set(_ort_sha caa79b622b24861cfd8f0ad91d3e17eedad7dfc1bb9b23f6bdff70fa5a0f2351)
    elseif(WIN32)
        set(_ort win-x64-${_ort_version}.zip)
        set(_ort_sha aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64" AND YOLAH_ONNX_CUDA)
        set(_ort linux-x64-gpu_cuda13-${_ort_version}.tgz)
        set(_ort_sha f7f4bdaa2db5edd0652e9c205f2cba18317f74af3bf2fdeefa34b5af160f10f0)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
        set(_ort linux-x64-${_ort_version}.tgz)
        set(_ort_sha bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)
    endif()
    if(_ort)
        include(FetchContent)
        FetchContent_Declare(onnxruntime
            URL https://github.com/microsoft/onnxruntime/releases/download/v${_ort_version}/onnxruntime-${_ort}
            URL_HASH SHA256=${_ort_sha}
            SOURCE_SUBDIR none)   # binaries: nothing to build
        FetchContent_MakeAvailable(onnxruntime)
        find_library(YOLAH_ONNX_LIB onnxruntime PATHS ${onnxruntime_SOURCE_DIR}/lib NO_DEFAULT_PATH REQUIRED)
        set(YOLAH_ONNX_FOUND ON)
        # Microsoft's WebGPU plugin: any GPU, through Vulkan (Linux) or Direct3D 12 (Windows).
        set(_webgpu https://files.pythonhosted.org/packages)
        if(WIN32)
            string(APPEND _webgpu /0e/12/25312b2220bdf969a6cdc937e0faad9d6456cadbd602e88bced36f1011af/onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64.whl)
            set(_webgpu_sha 00853e242f74f4b9072e1620bce9222547c2f988265eb674b5749680c8d62fb9)
        else()
            string(APPEND _webgpu /98/57/656e7b4071d754674fc9f749bcd9dc0229efc685b084ca71932a34d7cad4/onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_x86_64.whl)
            set(_webgpu_sha 791d991f2779ae23cdd273d4689413e798080cfa4b736012ec53da8cd14a7c79)
        endif()
        if(NOT APPLE)
            FetchContent_Declare(webgpu URL ${_webgpu} URL_HASH SHA256=${_webgpu_sha} DOWNLOAD_NAME webgpu.zip SOURCE_SUBDIR none)
            FetchContent_MakeAvailable(webgpu)
            file(GLOB YOLAH_WEBGPU ${webgpu_SOURCE_DIR}/onnxruntime_ep_webgpu/*.so ${webgpu_SOURCE_DIR}/onnxruntime_ep_webgpu/*.dll)
            file(COPY ${YOLAH_WEBGPU} DESTINATION ${CMAKE_CURRENT_BINARY_DIR})   # next to the executable
            if(WIN32)
                file(COPY ${webgpu_SOURCE_DIR}/onnxruntime_ep_webgpu/D3D12/D3D12Core.dll DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/D3D12)
            endif()
        endif()
        if(YOLAH_OPENVINO AND _ort MATCHES "^linux-x64-[0-9]")
            include(openvino.cmake)
        endif()
        message(STATUS "ONNX Runtime: ${YOLAH_ONNX_LIB}")
    else()
        message(STATUS "ONNX Runtime: no binary for this system, the ResNet players will run on the CPU")
    endif()
endif()

set(R "${YOLAH_ROOT}")
set(ENGINE_SOURCES
    ${R}/game/game.cpp ${R}/game/magic.cpp ${R}/game/move.cpp ${R}/game/zobrist.cpp
    ${R}/misc/misc.cpp
    ${R}/player/random_player.cpp ${R}/player/monte_carlo_player.cpp ${R}/player/micro_player.cpp ${R}/player/client_player.cpp
    ${R}/player/MCTS_mem_nn_player.cpp ${R}/player/human_player.cpp
    ${R}/player/heuristic.cpp ${R}/player/basic_minmax_player.cpp ${R}/player/transposition_table.cpp
    ${R}/player/heuristic_weights_learner.cpp ${R}/player/player.cpp
    ${R}/player/minmax_player.cpp ${R}/player/minmax_player2.cpp ${R}/player/minmax_nnue_player.cpp
    ${R}/player/minmax_nnue_quantized_player.cpp ${R}/player/yolah_features.cpp
    ${R}/player/minmax_nnue_baseline_player.cpp ${R}/player/minmax_nnue_dev_player.cpp
    ${R}/player/endgame_solver.cpp ${R}/player/points_solver.cpp ${R}/player/solo_region.cpp ${R}/player/search_table.cpp
    ${R}/player/features_net_player.cpp
    ${R}/player/alphazero_mcts.cpp ${R}/player/alphazero_mcts_player.cpp ${R}/player/hybrid_player.cpp ${R}/player/leaf_minimax.cpp ${R}/player/solver_player.cpp ${R}/player/policy_player.cpp
    ${R}/player/normal_play_solver.cpp ${R}/player/baby_table.cpp ${R}/player/baby_strategy.cpp ${R}/player/baby_player.cpp
    ${R}/nnue/nnue.cpp ${R}/nnue/nnue_quantized.cpp ${R}/nnue/nnue_persp.cpp ${R}/nnue/ffnn.cpp ${R}/nnue/ffnn_float.cpp
    ${R}/nnue/nn_evaluator.cpp ${R}/nnue/resnet.cpp ${R}/nnue/batched_evaluator.cpp
    ${R}/optimization/cem.cpp ${R}/optimization/nelder_mead.cpp
    ${R}/data/generate_games.cpp
)
if(YOLAH_TORCH_FOUND)
    list(APPEND ENGINE_SOURCES ${R}/nnue/resnet_torch.cpp)
endif()
if(YOLAH_ONNX_FOUND)
    list(APPEND ENGINE_SOURCES ${R}/nnue/resnet_onnx.cpp ${R}/nnue/openvino.cpp)
endif()
add_library(yolah_engine STATIC ${ENGINE_SOURCES})
target_include_directories(yolah_engine PUBLIC
    ${R}/game ${R}/misc ${R}/player ${R}/nnue ${R}/optimization ${R}/data ${R}/eigen ${R}/vcl)
# The processor: on x86 the networks use AVX2 (-march=native here, or the x86-64-v3 level for a
# binary given to others: -DYOLAH_PORTABLE=ON); elsewhere (ARM: Apple Silicon...) SIMDe
# implements the same intrinsics (misc/simd.h), downloaded like SDL3.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i.86")
    if(YOLAH_PORTABLE)
        set(YOLAH_ARCH_FLAGS -march=x86-64-v3)
    else()
        set(YOLAH_ARCH_FLAGS -march=native -mavx2)
    endif()
else()
    set(YOLAH_ARCH_FLAGS "")
    if(NOT YOLAH_PORTABLE AND NOT APPLE)
        set(YOLAH_ARCH_FLAGS -mcpu=native)
    endif()
    include(FetchContent)
    FetchContent_Declare(simde
        GIT_REPOSITORY https://github.com/simd-everywhere/simde.git
        GIT_TAG v0.8.2
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(simde)
    target_include_directories(yolah_engine PUBLIC ${simde_SOURCE_DIR})
endif()
if(WIN32)   # clang-cl reads the options of clang behind /clang:
    list(TRANSFORM YOLAH_ARCH_FLAGS PREPEND "/clang:")
    target_compile_options(yolah_engine PRIVATE ${YOLAH_ARCH_FLAGS} /clang:-O3 /clang:-ffast-math /clang:-funroll-loops /utf-8 /bigobj -w)
else()
    target_compile_options(yolah_engine PRIVATE ${YOLAH_ARCH_FLAGS} -ffast-math -funroll-loops -w)
endif()
# clang takes -ffast-math at its word: a comparison with an infinity may give anything. GCC: unchanged.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    if(WIN32)
        target_compile_options(yolah_engine PRIVATE /clang:-fno-finite-math-only)
    else()
        target_compile_options(yolah_engine PRIVATE -fno-finite-math-only)
    endif()
endif()
target_link_libraries(yolah_engine PUBLIC OpenMP::OpenMP_CXX Threads::Threads Boost::headers)
if(TBB_FOUND)
    target_link_libraries(yolah_engine PUBLIC TBB::tbb)
endif()
if(YOLAH_TORCH_FOUND)
    target_compile_definitions(yolah_engine PUBLIC ENABLE_TORCH)
    target_include_directories(yolah_engine PUBLIC ${TORCH_INCLUDE_DIRS})
    target_link_libraries(yolah_engine PUBLIC ${TORCH_LIBRARIES})
endif()

if(YOLAH_ONNX_FOUND)
    target_compile_definitions(yolah_engine PUBLIC ENABLE_ONNX)
    target_include_directories(yolah_engine PUBLIC ${onnxruntime_SOURCE_DIR}/include)
    target_link_libraries(yolah_engine PUBLIC ${YOLAH_ONNX_LIB})
endif()

# ── the application ─────────────────────────────────────────────────────────
add_executable(yolah_app yolah_app.cpp)
target_include_directories(yolah_app PRIVATE third_party)
if(WIN32)
    target_compile_options(yolah_app PRIVATE ${YOLAH_ARCH_FLAGS} /clang:-O3 /utf-8 /bigobj -Wno-unused-function)
    # The paths and the texts are UTF-8 everywhere: the manifest makes it the code page of the process.
    target_sources(yolah_app PRIVATE packaging/yolah.manifest packaging/yolah.rc)
    set_target_properties(yolah_app PROPERTIES WIN32_EXECUTABLE ON)   # no console window
else()
    target_compile_options(yolah_app PRIVATE ${YOLAH_ARCH_FLAGS} -Wall -Wno-unused-function)
endif()
target_compile_definitions(yolah_app PRIVATE
    YOLAH_APP_ASSETS="${CMAKE_CURRENT_SOURCE_DIR}/assets"
    YOLAH_APP_ROOT="${YOLAH_ROOT}")
if(YOLAH_TORCH_FOUND)
    target_compile_definitions(yolah_app PRIVATE YOLAH_APP_TORCH)
endif()
target_link_libraries(yolah_app PRIVATE yolah_engine SDL3::SDL3)

# The ONNX networks on each device: accuracy and speed (cmake --build ... --target onnx_check).
if(YOLAH_ONNX_FOUND)
    add_executable(onnx_check EXCLUDE_FROM_ALL ${R}/test/onnx_check_main.cpp ${R}/test/resnet_check.cpp)
    target_include_directories(onnx_check PRIVATE ${R}/test)
    target_link_libraries(onnx_check PRIVATE yolah_engine)
endif()

# Windows looks for the libraries next to the executable first (System32 has an old onnxruntime.dll).
if(WIN32)
    set(YOLAH_DLLS $<TARGET_RUNTIME_DLLS:yolah_app> "${YOLAH_OMP_DLL}")
    if(YOLAH_ONNX_FOUND)
        file(GLOB _ort_dlls "${onnxruntime_SOURCE_DIR}/lib/*.dll")
        list(APPEND YOLAH_DLLS ${_ort_dlls})
    endif()
    add_custom_command(TARGET yolah_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${YOLAH_DLLS} $<TARGET_FILE_DIR:yolah_app>
        COMMAND_EXPAND_LISTS)
endif()
