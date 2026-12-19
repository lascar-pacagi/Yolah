// onnx_check_main.cpp — an ONNX network (nnue/resnet_onnx.h) on a device: its outputs against
// PyTorch's, then its speed.
//
//   onnx_check NETWORK.onnx DEVICE [VECTORS.test.bin]        DEVICE: cpu, webgpu, openvino-gpu, openvino-npu, cuda..., auto
#include "resnet_onnx.h"
#include "openvino.h"
#include "resnet_check.h"
#include "magic.h"
#include "zobrist.h"
#include <cstdio>
#include <exception>

int main(int argc, char* argv[]) {
    if (const auto code = nn::openvino_main(argc, argv)) return *code;
    if (argc < 3) { std::fprintf(stderr, "onnx_check NETWORK.onnx DEVICE [VECTORS.test.bin]\n"); return 2; }
    magic::init();
    zobrist::init();
    try {
        nn::ResNetOnnx net(argv[1], argv[2]);
        std::printf("%s\n", net.info().c_str());
        bool ok = true;
        // OpenVINO computes in half precision.
        const float tolerance = net.device().starts_with("openvino-") ? 2e-2f : 2e-3f;
        if (argc > 3) ok = test::resnet_check(net, argv[3], tolerance);
        const bool cpu = net.device() == "cpu";
        for (size_t batch : {1, 16, 64})
            std::printf("batch %3zu: %.0f positions/s\n", batch, test::resnet_bench(net, batch, cpu ? 1 : 1024 / batch));
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
