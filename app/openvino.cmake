# The folder openvino/ next to the executable (nnue/openvino.h): the OpenVINO plugin of ONNX Runtime
# and, for the user to have nothing to install, Intel's drivers of its GPUs (OpenCL) and NPUs (Level
# Zero), from their official releases. All under the MIT or Apache 2.0 licenses (openvino/licenses).
# The drivers want glibc 2.38; on an older system they do not load, and WebGPU is used.
set(_ov ${CMAKE_CURRENT_BINARY_DIR}/openvino)
set(_dl ${CMAKE_CURRENT_BINARY_DIR}/_deps/openvino)
set(_gh https://github.com)
set(_parts   # name, URL, SHA-256
    plugin.whl https://files.pythonhosted.org/packages/d8/01/456c195870a76af4e035046042910b4974d52ea5a8fb268765eea14e1766/onnxruntime_ep_openvino-1.9.0-py3-none-manylinux_2_28_x86_64.whl dc354a128868312a98bce8adf2540b8eb4c40190f307d55f2227d8979b28bc40
    npu.tar.gz ${_gh}/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz 884a461b152281f259cd6759a8ae17a77968712b939543607360ec562d4741fc
    ze.deb ${_gh}/oneapi-src/level-zero/releases/download/v1.37.0/libze1_1.37.0%2Bu22.04_amd64.deb 697fae371d44ddc18c64aabfcd7487db12170901fd4e6a752dd32c9c95918b30
    opencl.deb ${_gh}/intel/compute-runtime/releases/download/26.44.40734.8/intel-opencl-icd_26.44.40734.8-0_amd64.deb 9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22
    gmm.deb ${_gh}/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb 053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d
    igc.deb ${_gh}/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb 552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f
    igcocl.deb ${_gh}/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6)
file(SHA256 ${CMAKE_CURRENT_LIST_FILE} _stamp)   # again when this file changes (the downloads are kept)
set(_old "")
if(EXISTS ${_ov}/stamp)
    file(READ ${_ov}/stamp _old)
endif()
if(NOT _old STREQUAL _stamp)
    file(REMOVE_RECURSE ${_ov} ${_dl}/x)
    while(_parts)
        list(POP_FRONT _parts _name _url _sha)
        message(STATUS "OpenVINO: ${_name}")
        file(DOWNLOAD ${_url} ${_dl}/${_name} EXPECTED_HASH SHA256=${_sha})
        file(ARCHIVE_EXTRACT INPUT ${_dl}/${_name} DESTINATION ${_dl}/x/${_name})
    endwhile()
    file(GLOB_RECURSE _debs ${_dl}/x/npu.tar.gz/*.deb)
    foreach(_deb ${_debs})   # a .deb inside the NPU's archive
        get_filename_component(_name ${_deb} NAME)
        if(NOT _name MATCHES "-fw-")   # the firmware is the system's
            file(ARCHIVE_EXTRACT INPUT ${_deb} DESTINATION ${_dl}/x/${_name})
        endif()
    endforeach()
    file(GLOB _data ${_dl}/x/*/data.tar*)
    foreach(_tar ${_data})
        get_filename_component(_dir ${_tar} DIRECTORY)
        file(ARCHIVE_EXTRACT INPUT ${_tar} DESTINATION ${_dir})
    endforeach()
    # Each library once, under the name it is looked for by.
    foreach(_lib
            libonnxruntime_providers_openvino_plugin.so libopenvino.so.2651 libopenvino_onnx_frontend.so.2651 libopenvino_ir_frontend.so.2651
            libopenvino_intel_gpu_plugin.so libopenvino_intel_npu_plugin.so libtbb.so.12 cache.json
            libze_loader.so.1 libze_tracing_layer.so.1 libze_validation_layer.so.1 libze_intel_npu.so.1 libopenvino_intel_npu_compiler.so libopenvino_intel_npu_compiler_loader.so
            libigdrcl.so libigdgmm.so.12 libigc.so.2 libigdfcl.so.2 libigc-clang.so.23.0git libopencl-clang2.so.22.1)
        file(GLOB_RECURSE _found ${_dl}/x/*/${_lib})
        list(LENGTH _found _n)
        if(NOT _n EQUAL 1)
            message(FATAL_ERROR "OpenVINO: ${_n} files ${_lib}")
        endif()
        file(REAL_PATH ${_found} _real)
        file(COPY_FILE ${_real} ${_dl}/one)
        file(MAKE_DIRECTORY ${_ov})
        file(RENAME ${_dl}/one ${_ov}/${_lib})
    endforeach()
    file(WRITE ${_ov}/vendors/intel.icd "libigdrcl.so\n")
    foreach(_l intel/linux-npu-driver/v1.39.1/LICENSE.md intel/compute-runtime/26.44.40734.8/LICENSE.md
               intel/intel-graphics-compiler/v2.43.9/LICENSE.md oneapi-src/level-zero/v1.37.0/LICENSE
               openvinotoolkit/openvino/2026.5.1/LICENSE)
        string(REPLACE "/" "-" _name ${_l})
        file(DOWNLOAD https://raw.githubusercontent.com/${_l} ${_ov}/licenses/${_name} STATUS _status)
        list(GET _status 0 _code)
        if(_code)
            message(FATAL_ERROR "OpenVINO: license ${_l}: ${_status}")
        endif()
    endforeach()
    file(GLOB _notices ${_dl}/x/plugin.whl/onnxruntime_ep_openvino/third-party-programs.txt)
    file(COPY ${_notices} DESTINATION ${_ov}/licenses)
    file(REMOVE_RECURSE ${_dl}/x)
    file(WRITE ${_ov}/stamp ${_stamp})
endif()
# The loader of the OpenCL drivers, where the system that builds has it.
find_file(YOLAH_OPENCL_LOADER NAMES libOpenCL.so.1 PATHS /usr/lib64 /usr/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
if(YOLAH_OPENCL_LOADER)
    file(REAL_PATH ${YOLAH_OPENCL_LOADER} _real)
    configure_file(${_real} ${_ov}/libOpenCL.so.1 COPYONLY)
endif()
message(STATUS "OpenVINO: ${_ov}")
