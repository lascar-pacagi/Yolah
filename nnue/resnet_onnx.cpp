#ifdef ENABLE_ONNX
#include "resnet_onnx.h"
#include "openvino.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>
#ifdef _WIN32
#include <windows.h>
#endif

namespace nn {

namespace {
    // The official binaries of ONNX Runtime send usage data to Microsoft unless this variable is
    // set before their initialization: here, before main (no other thread reads the environment).
    [[maybe_unused]] const int no_telemetry =
#ifdef _WIN32
        _putenv_s("ORT_DISABLE_TELEMETRY", "1");
#else
        setenv("ORT_DISABLE_TELEMETRY", "1", 1);
#endif

    // The devices, best first, and their names in ONNX Runtime.
    struct Device { const char *name, *provider; };
    constexpr Device DEVICES[] = {
        {"coreml", "CoreMLExecutionProvider"}, {"cuda", "CUDAExecutionProvider"},
        {"directml", "DmlExecutionProvider"},
        {"openvino-gpu", "OpenVINOExecutionProvider"}, {"openvino-npu", "OpenVINOExecutionProvider"},   // openvino.h
        {"webgpu", "WebGpuExecutionProvider"}, {"cpu", "CPUExecutionProvider"},
    };

    std::filesystem::path executable_folder() {
#ifdef _WIN32
        wchar_t path[32768];
        const DWORD n = GetModuleFileNameW(nullptr, path, DWORD(std::size(path)));
        return std::filesystem::path(path, path + n).parent_path();
#else
        std::error_code ec;   // no /proc on macOS: an empty path, and no plugin
        return std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
#endif
    }

    // One for the process, never destroyed: a plugin is registered once, and its threads may
    // outlive main.
    Ort::Env& environment() {
        static Ort::Env& env = *[] {
            auto* e = new Ort::Env(ORT_LOGGING_LEVEL_ERROR, "yolah");
#ifdef _WIN32
            const auto plugin = executable_folder() / "onnxruntime_providers_webgpu.dll";
#else
            const auto plugin = executable_folder() / "libonnxruntime_providers_webgpu.so";
#endif
            if (std::filesystem::exists(plugin)) {
                try {
                    e->RegisterExecutionProviderLibrary("webgpu", plugin.native());
                } catch (const Ort::Exception&) {}   // no Vulkan on this machine: the other devices
            }
            return e;
        }();
        return env;
    }

    // The GPU of a plugin: the discrete one where there are two (laptops). Empty without a GPU.
    std::vector<Ort::ConstEpDevice> plugin_gpu(const std::string& provider) {
        std::vector<Ort::ConstEpDevice> res;
        for (const Ort::ConstEpDevice& d : environment().GetEpDevices()) {
            if (provider != d.EpName() || d.Device().Type() != OrtHardwareDeviceType_GPU) continue;
            const char* discrete = d.Device().Metadata().GetValue("Discrete");
            if (res.empty()) res.push_back(d);
            else if (discrete && std::string(discrete) == "1") res.front() = d;
        }
        return res;
    }

    // OpenVINO's "GPU" or "NPU": its plugin is loaded at the first call, only after a trial
    // (openvino.h) or in the process of a trial.
    std::vector<Ort::ConstEpDevice> openvino_device(const std::string& type) {
        static std::once_flag once;
        std::call_once(once, [] {
            if (openvino_plugin().empty()) return;
            openvino_load_drivers();
            try {
                environment().RegisterExecutionProviderLibrary("openvino", openvino_plugin().native());
            } catch (const Ort::Exception&) {}
        });
        for (const Ort::ConstEpDevice& d : environment().GetEpDevices()) {
            const char* name = d.EpMetadata().GetValue("ov_device");   // "GPU.0" where there are two
            if (std::string("OpenVINOExecutionProvider") == d.EpName() && name && std::string(name).starts_with(type)) return {d};
        }
        return {};
    }

    bool is_openvino(const std::string& device) { return device.starts_with("openvino-"); }

    bool has_provider(const std::string& provider) {
        if (provider == "OpenVINOExecutionProvider") return !openvino_plugin().empty();
        if (!plugin_gpu(provider).empty()) return true;
        const auto all = Ort::GetAvailableProviders();
        return std::find(all.begin(), all.end(), provider) != all.end();
    }
}

bool onnx_gpu() {
    return std::any_of(std::begin(DEVICES), std::end(DEVICES), [](const Device& d) {
        return std::string(d.name) != "cpu" && has_provider(d.provider);
    });
}

ResNetOnnx::ResNetOnnx(const std::string& filename, const std::string& device, size_t preferred_batch)
    : wanted(device), preferred_batch(std::max<size_t>(1, preferred_batch)) {
    load(filename);
}

std::vector<ResNetOnnx::Net> ResNetOnnx::open(const std::string& file, const std::string& device) const {
    std::vector<size_t> sizes{0};
    if (device == "openvino-npu") {
        sizes = {1};   // as fast as larger ones, long to compile; those of 2, 4 and 8 gave wrong results
    } else if (device == "coreml" || device == "openvino-gpu") {
        sizes = {1, 16, preferred_batch};
        std::sort(sizes.begin(), sizes.end());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        std::erase_if(sizes, [&](size_t n) { return n > preferred_batch; });
    }
    std::vector<Net> res;
    for (size_t n : sizes) {
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        // On the processor, the denormal activations of this network slow it down (see resnet.cpp).
        options.AddConfigEntry("session.set_denormal_as_zero", "1");
        // Its threads sleep between two calls: spinning, they take the processor from the other AI.
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        if (n) options.AddFreeDimensionOverrideByName("batch", int64_t(n));
        if (device == "coreml") {
            // The GPU: the Neural Engine is 18 times slower on this network (M5 Max, batch 64).
            options.AppendExecutionProvider("CoreML", std::unordered_map<std::string, std::string>{
                {"ModelFormat", "MLProgram"}, {"MLComputeUnits", "CPUAndGPU"}, {"RequireStaticInputShapes", "1"}});
        } else if (device == "cuda") {
            options.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
        } else if (device == "directml") {
            options.DisableMemPattern();              // required by DirectML, like
            options.SetExecutionMode(ORT_SEQUENTIAL); // this mode
            options.AppendExecutionProvider("DML", {});
        } else if (is_openvino(device)) {
            const auto found = openvino_device(device == "openvino-npu" ? "NPU" : "GPU");
            if (found.empty()) throw Ort::Exception("no such device", ORT_FAIL);
            options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            options.AppendExecutionProvider_V2(environment(), found, std::unordered_map<std::string, std::string>{});
        } else if (device == "webgpu") {
            options.AppendExecutionProvider_V2(environment(), plugin_gpu("WebGpuExecutionProvider"),
                                               std::unordered_map<std::string, std::string>{});
        }
        const std::filesystem::path path(file);       // its c_str(): wide on Windows, as ONNX Runtime wants
        res.push_back({n, Ort::Session(environment(), path.c_str(), options)});
    }
    return res;
}

void ResNetOnnx::load(const std::string& file) {
    std::lock_guard lock(mutex);
    if (!std::filesystem::exists(file)) throw std::runtime_error("ResNetOnnx: cannot open " + file);
    std::string errors;
    bool known = false;
    for (const Device& d : DEVICES) {
        if (wanted != "auto" && wanted != d.name) continue;
        known = true;
        if (!has_provider(d.provider)) { errors += std::string("\n  ") + d.name + ": not in this ONNX Runtime"; continue; }
        // "auto": the trial. A device asked for by its name is not tried (the trial itself does so).
        if (is_openvino(d.name) && wanted == "auto" && !openvino_works(file, d.name)) {
            errors += std::string("\n  ") + d.name + ": failed its trial";
            continue;
        }
        try {
            std::vector<Net> opened = open(file, d.name);
            // Each session once: the compilation for the GPU, and a device that does not work is seen here.
            const Yolah start;
            const Move none = Move::none();
            for (Net& net : opened) {
                const std::vector<Request> in(std::max<size_t>(1, net.batch), Request{&start, &none, 1});
                std::vector<Result> out(in.size());
                run(net, in, out);
            }
            nets = std::move(opened);
            dev = d.name;
            filename = file;
            return;
        } catch (const Ort::Exception& e) {
            errors += std::string("\n  ") + d.name + ": " + e.what();
        }
    }
    if (!known) throw std::invalid_argument("ResNetOnnx: unknown device \"" + wanted + "\"");
    throw std::runtime_error("ResNetOnnx: cannot run " + file + errors);
}

void ResNetOnnx::reload(const std::string& file) { load(file); }

std::string ResNetOnnx::info() const { return "ResNetOnnx (" + filename + ", " + dev + ")"; }

// in.size() ≤ net.batch (or any size when net.batch is 0); the rest of the batch is padding.
void ResNetOnnx::run(Net& net, std::span<const Request> in, std::span<Result> out) {
    const size_t n = std::max(in.size(), net.batch);
    input.assign(n * INPUT_FLOATS, 0.0f);
    for (size_t i = 0; i < in.size(); i++) encode_planes(*in[i].state, &input[i * INPUT_FLOATS]);
    const int64_t shape[4] = {int64_t(n), PLANES, 8, 8};
    static const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const Ort::Value x = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4);
    const char* in_names[] = {"planes"};
    const char* out_names[] = {"value", "policy"};
    const auto outputs = net.session.Run(Ort::RunOptions{nullptr}, in_names, &x, 1, out_names, 2);
    const float* v = outputs[0].GetTensorData<float>();
    const float* p = outputs[1].GetTensorData<float>();
    for (size_t i = 0; i < in.size(); i++) {
        out[i].value = v[i];
        const float* row = p + i * NUM_ACTIONS;
        for (uint16_t m = 0; m < in[i].nb_moves; m++) out[i].logits[m] = row[action_index(in[i].moves[m])];
    }
}

void ResNetOnnx::evaluate(std::span<const Request> in, std::span<Result> out) {
    if (out.size() < in.size()) throw std::invalid_argument("ResNetOnnx::evaluate: output span too small");
    std::lock_guard lock(mutex);
    while (!in.empty()) {
        // the smallest batch that holds what is left, else the largest
        auto net = std::find_if(nets.begin(), nets.end(), [&](const Net& s) { return s.batch == 0 || s.batch >= in.size(); });
        if (net == nets.end()) --net;
        const size_t n = net->batch ? std::min(in.size(), net->batch) : in.size();
        run(*net, in.first(n), out.first(n));
        in = in.subspan(n);
        out = out.subspan(n);
    }
}

} // namespace nn
#endif // ENABLE_ONNX
