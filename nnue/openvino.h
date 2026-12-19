#ifndef YOLAH_OPENVINO_H
#define YOLAH_OPENVINO_H
// openvino.h — Intel's OpenVINO for the ONNX networks (resnet_onnx.h): the Arc GPUs, far faster than
// through WebGPU, and the NPUs of the Core Ultra. Linux only.
//
// The folder openvino/ next to the executable (app/openvino.cmake) holds the plugin of ONNX Runtime
// and Intel's drivers: nothing to install. It is used only on a machine whose display adapters are
// all Intel's: with an NVIDIA or AMD card, nothing here is loaded and WebGPU is used.
//
// A driver may kill the process, or give wrong numbers without an error. So each network is first
// tried on the device in another process (this executable, started again), which compares it with the
// processor. At the first failure: the next device.
#ifdef ENABLE_ONNX
#include <filesystem>
#include <optional>
#include <string>

namespace nn {

// To be called first in main. In the process of a trial: makes it and returns the exit code.
// Otherwise prepares OpenVINO, if it can be of use here; without this call it is never used.
std::optional<int> openvino_main(int argc, char* argv[]);

// The plugin to register; empty when OpenVINO is not to be used on this machine.
const std::filesystem::path& openvino_plugin();

// Whether the network gives the right results on "openvino-gpu" or "openvino-npu" (the trial; its
// answer is kept in ~/.cache/yolah/openvino-trials until the application, the network or the kernel
// changes).
bool openvino_works(const std::string& network, const std::string& device);

// The drivers of the folder, loaded before the plugin, which then finds them by name.
void openvino_load_drivers();

} // namespace nn

#endif // ENABLE_ONNX
#endif
