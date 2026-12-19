#ifdef ENABLE_ONNX
#include "openvino.h"
#if defined(__linux__) && defined(__x86_64__)
#include "resnet_onnx.h"
#include "magic.h"
#include "misc.h"
#include "zobrist.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <spawn.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace nn {

namespace {
    namespace fs = std::filesystem;
    constexpr const char* TRIAL = "--openvino-trial";
    constexpr auto TRIAL_TIME = std::chrono::seconds(60);   // the NPU's compiler is slow the first time
    enum { PASSED = 0, NOT_RUN = 2, WRONG = 3 };   // the exit codes of a trial
    fs::path folder;   // openvino/; empty: not used

    // The display adapters (class 03) and the accelerators (class 12) of the PCI bus.
    bool intel_only() {
        bool intel = false;
        std::error_code ec;
        for (const auto& d : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
            std::string type, vendor;
            std::ifstream(d.path() / "class") >> type;
            std::ifstream(d.path() / "vendor") >> vendor;
            const bool display = type.starts_with("0x03");
            if (!display && !type.starts_with("0x12")) continue;
            if (vendor == "0x8086") intel = true;
            else if (display) return false;
        }
        return intel;
    }

    // Random positions, on the processor and on the device. Only a small error passes: that of
    // half precision is 0.1 to 0.3 on the logits; when it is larger, the moves of the policy change.
    int trial(const std::string& network, const std::string& device) {
        constexpr size_t N = 16;
        magic::init();
        zobrist::init();
        PRNG prng(42);
        std::vector<Yolah> states(N);
        std::vector<Yolah::MoveList> moves(N);
        std::vector<Request> in(N);
        std::vector<Result> expected(N), out(N);
        for (size_t i = 0; i < N; i++) {
            for (size_t k = 0; k < 3 * i && !states[i].game_over(); k++) {
                states[i].moves(moves[i]);
                states[i].play(moves[i][reduce(prng.rand<uint32_t>(), moves[i].size())]);
            }
            states[i].moves(moves[i]);
            in[i] = {&states[i], moves[i].begin(), static_cast<uint16_t>(moves[i].size())};
        }
        ResNetOnnx(network, "cpu").evaluate(in, expected);
        ResNetOnnx net(network, device);
        // All together, one by one, and a batch that is not full.
        for (const size_t batch : {N, size_t(1), size_t(5)}) {
            for (size_t i = 0; i < N; i += batch) {
                const size_t n = std::min(batch, N - i);
                net.evaluate(std::span(in).subspan(i, n), std::span(out).subspan(i, n));
            }
            for (size_t i = 0; i < N; i++) {
                if (!(std::fabs(out[i].value - expected[i].value) < 0.05f)) return WRONG;   // a NaN fails too
                for (size_t m = 0; m < in[i].nb_moves; m++)
                    if (!(std::fabs(out[i].logits[m] - expected[i].logits[m]) < 0.5f)) return WRONG;
            }
        }
        return PASSED;
    }

    // The exit code; -1 when there is none (a crash, too long).
    int start_trial(const std::string& network, const std::string& device) {
        std::error_code ec;
        const std::string self = fs::read_symlink("/proc/self/exe", ec).string();
        std::string args[] = {self, TRIAL, network, device};
        char* argv[] = {args[0].data(), args[1].data(), args[2].data(), args[3].data(), nullptr};
        posix_spawn_file_actions_t files;
        posix_spawn_file_actions_init(&files);
        posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&files, 1, "/dev/null", O_WRONLY, 0);
        posix_spawn_file_actions_addopen(&files, 2, "/dev/null", O_WRONLY, 0);
        pid_t pid;
        const int error = posix_spawn(&pid, self.c_str(), &files, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&files);
        if (error) return -1;
        const auto end = std::chrono::steady_clock::now() + TRIAL_TIME;
        for (;;) {
            int status = 0;
            const pid_t r = waitpid(pid, &status, WNOHANG);
            if (r == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            if (r < 0 && errno != EINTR) return -1;
            if (std::chrono::steady_clock::now() > end) {
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // The answers of the trials, which take seconds, are kept from one run to the next: one line
    // each, a key and the exit code. The key has all that may change the answer: the network, the
    // plugin and the drivers (the stamp of openvino.cmake), the kernel, the devices' environment.
    fs::path memory() {
        const char* cache = std::getenv("XDG_CACHE_HOME");
        if (cache && *cache) return fs::path(cache) / "yolah" / "openvino-trials";
        const char* home = std::getenv("HOME");
        return home && *home ? fs::path(home) / ".cache" / "yolah" / "openvino-trials" : fs::path();
    }

    std::string key(const std::string& network, const std::string& device) {
        std::error_code ec;
        const fs::path file(network);
        std::string res = device + " " + file.filename().string() + " " + std::to_string(fs::file_size(file, ec)) + " "
                        + std::to_string(fs::last_write_time(file, ec).time_since_epoch().count());
        std::string stamp;
        std::ifstream(folder / "stamp") >> stamp;
        utsname u{};
        uname(&u);
        res += " " + stamp + " " + u.release;
        // Ours are in the folder, whose path changes (AppImage): only those of the user count.
        for (const char* name : {"OCL_ICD_VENDORS", "ZE_ENABLE_ALT_DRIVERS"})
            if (const char* v = std::getenv(name); v && !std::string(v).starts_with(folder.string())) res += std::string(" ") + v;
        std::replace(res.begin(), res.end(), '\n', ' ');
        return res;
    }

    std::optional<int> recall(const std::string& k) {
        std::ifstream in(memory());
        std::optional<int> res;
        for (std::string line; std::getline(in, line);)
            if (line.size() == k.size() + 2 && line.starts_with(k)) res = line.back() - '0';
        return res;
    }

    void remember(const std::string& k, int code) {
        std::error_code ec;
        fs::create_directories(memory().parent_path(), ec);
        std::ofstream(memory(), std::ios::app) << k + " " + std::to_string(code) + "\n";
    }
}

std::optional<int> openvino_main(int argc, char* argv[]) {
    const bool is_trial = argc == 4 && !std::strcmp(argv[1], TRIAL);
    std::error_code ec;
    const fs::path here = fs::read_symlink("/proc/self/exe", ec).parent_path() / "openvino";
    const char* off = std::getenv("YOLAH_OPENVINO");   // 0: never
    if (!(off && !std::strcmp(off, "0")) && fs::exists(here / "libonnxruntime_providers_openvino_plugin.so", ec) && intel_only()) {
        folder = here;
        // Our drivers rather than the system's, which may be absent, or not work. Set here, before
        // any thread. The .icd names a library without its path: it is already loaded.
        if (fs::exists(here / "libigdrcl.so", ec)) setenv("OCL_ICD_VENDORS", (here / "vendors").c_str(), 0);
        if (fs::exists(here / "libze_intel_npu.so.1", ec)) setenv("ZE_ENABLE_ALT_DRIVERS", (here / "libze_intel_npu.so.1").c_str(), 0);
    }
    if (!is_trial) return std::nullopt;
    int code = NOT_RUN;
    try {
        if (!folder.empty()) code = trial(argv[2], argv[3]);
    } catch (const std::exception&) {}
    _exit(code);   // without the destructors of the drivers
}

const fs::path& openvino_plugin() {
    static const fs::path none, plugin = folder / "libonnxruntime_providers_openvino_plugin.so";
    return folder.empty() ? none : plugin;
}

void openvino_load_drivers() {
    // Each after those it needs. An absent one (a system too old for it): its device is not listed.
    // The layers of Level Zero: the loader would take the system's, and those of another version hide the NPU.
    for (const char* name : {"libigdgmm.so.12", "libopencl-clang2.so.22.1", "libigc-clang.so.23.0git", "libigc.so.2", "libigdfcl.so.2",
                             "libigdrcl.so", "libOpenCL.so.1",
                             "libze_tracing_layer.so.1", "libze_validation_layer.so.1", "libze_loader.so.1"})
        dlopen((folder / name).c_str(), RTLD_LAZY | RTLD_LOCAL);
}

bool openvino_works(const std::string& network, const std::string& device) {
    if (folder.empty()) return false;
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::string>, bool> known;
    std::lock_guard lock(mutex);
    const auto [it, fresh] = known.try_emplace({network, device}, false);
    if (fresh) {
        const std::string k = key(network, device);
        std::optional<int> code = recall(k);
        if (!code) {
            code = start_trial(network, device);
            if (*code == PASSED || *code == WRONG) remember(k, *code);   // no device, a crash: perhaps not the next time
        }
        it->second = *code == PASSED;
    }
    return it->second;
}

} // namespace nn

#else   // no OpenVINO here

namespace nn {
std::optional<int> openvino_main(int, char*[]) { return std::nullopt; }
const std::filesystem::path& openvino_plugin() { static const std::filesystem::path none; return none; }
bool openvino_works(const std::string&, const std::string&) { return false; }
void openvino_load_drivers() {}
} // namespace nn

#endif
#endif // ENABLE_ONNX
