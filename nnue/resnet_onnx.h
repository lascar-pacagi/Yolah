#ifndef RESNET_ONNX_H
#define RESNET_ONNX_H
// resnet_onnx.h — ONNX Runtime backend: the .onnx network written by
// nnue/resnet_export.py --onnx, on the GPU of the machine without libtorch:
//   "coreml"   macOS (Apple's GPU, through Metal);
//   "cuda"     Linux, Windows (NVIDIA; the GPU package of ONNX Runtime);
//   "directml" Windows (any GPU; an ONNX Runtime built with DirectML);
//   "openvino-gpu", "openvino-npu"  Linux, machines whose only GPU is Intel's (openvino.h);
//   "webgpu"   Linux (Vulkan), Windows (Direct3D 12): any GPU, with Microsoft's plugin, a
//              library next to the executable;
//   "cpu"      everywhere;
//   "auto"     the first of these the library has and that starts.
//
// CoreML and OpenVINO compile the network for one batch size: one
// session per size (1, 16 and the preferred batch), a batch being cut or
// padded to fit. The other devices take any size: one session.
#ifdef ENABLE_ONNX
#include "nn_evaluator.h"
#include <onnxruntime_cxx_api.h>
#include <mutex>
#include <string>
#include <vector>

namespace nn {

// Whether one of the devices other than the processor is there.
bool onnx_gpu();

class ResNetOnnx final : public Evaluator {
public:
    ResNetOnnx(const std::string& filename, const std::string& device = "auto", size_t preferred_batch = 64);

    void evaluate(std::span<const Request> in, std::span<Result> out) override;
    size_t preferred_batch_size() const override { return preferred_batch; }
    std::string info() const override;
    void reload(const std::string& filename) override;
    const std::string& device() const { return dev; }   // the one in use

private:
    struct Net {
        size_t batch;            // 0: any size
        Ort::Session session;
    };
    void load(const std::string& filename);
    std::vector<Net> open(const std::string& filename, const std::string& device) const;
    void run(Net& net, std::span<const Request> in, std::span<Result> out);

    std::string filename, wanted, dev;
    size_t preferred_batch;
    std::vector<Net> nets;       // by increasing batch
    std::mutex mutex;            // one batch at a time (callers are batched anyway)
    std::vector<float> input;
};

} // namespace nn

#endif // ENABLE_ONNX
#endif
