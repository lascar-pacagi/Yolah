# Porting the application (branch `portable`)

Goal of version 1: the application on Windows, macOS and Linux, easy to install, with the perfect
player of Baby Yolah and the networks retrained. The engine on `main` must not change: on x86 the
code compiled is the same as before.

## Done

- `misc/simd.h`: the networks' intrinsics (AVX2, about 55 of them, in `nnue/` and
  `player/minmax_nnue_dev_player.cpp`). On x86 it is `<immintrin.h>` itself. Elsewhere
  (ARM: Apple Silicon), [SIMDe](https://github.com/simd-everywhere/simde) (header-only, MIT)
  implements the same intrinsics with NEON. VNNI stays behind `USE_VNNI`.
- `app/CMakeLists.txt`: the processor flags depend on the architecture. On x86,
  `-march=native -mavx2` as before, or `-march=x86-64-v3` with `-DYOLAH_PORTABLE=ON` (a binary
  for other machines: AVX2, FMA, BMI2). Elsewhere, no x86 flag, and SIMDe v0.8.2 is downloaded by
  CMake (FetchContent, like SDL3).
- Checked on x86 (Linux):
  - SIMDe in plain C (`-DYOLAH_FORCE_SIMDE`, no native instruction) gives the same 100 games as
    AVX2 (moves, cards, nodes; NNUE network, deck prototype). It is 16 times slower in plain C;
    with NEON it is vectorised.
  - the application builds with `-DYOLAH_PORTABLE=ON -DYOLAH_APP_TORCH=OFF`.

## Done on the Mac (Apple Silicon, M5 Max, Apple clang)

Build (`libomp` is found through `brew --prefix`, no option needed):

```
brew install cmake ninja libomp boost
cmake -S app -B app/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DYOLAH_APP_TORCH=OFF
cmake --build app/build
./app/build/yolah_app
```

- Fixed for clang/libc++:
  - `std::execution::par_unseq` (absent from libc++): `misc/parallel.h`, an OpenMP loop there, the
    same call as before with libstdc++;
  - `_pext_u64` (BMI2, not in SIMDe): a loop in `misc/simd.h`;
  - the denormals flags of `nnue/resnet.cpp`: the FZ bit of FPCR on ARM;
  - `--screenshot`: SDL's `dummy` video driver (`offscreen` wants EGL on macOS).
- NNUE with NEON against x86: the same 100 games as the file made on Linux (moves, cards, nodes;
  17 970 200 nodes), with Apple clang and with GCC 16. From `tmp/deck`:
  `deck duel --a 11 --b 28 --n 50 --seed 101 --depth 3 --card-plies 3 --eval nnue --games out.g`,
  then compare columns 1 to 11 (the 12th is the time).
- Speed of these games, per thread (6 threads here; the thread count of the Linux file is not known):

  | | thousands of nodes/s |
  |---|---|
  | Linux file, AVX2 | 119 |
  | Mac, SIMDe alone | 61 |
  | Mac, SIMDe and SDOT | 145 |

  SDOT (`yolah_sdot`, `misc/simd.h`) replaces the emulation of `maddubs` + `madd` in
  `nnue_persp.cpp`, `nnue_quantized.cpp` and `sparse_matvec.h`. It is exact only because the
  activations are in [0, 64]: not to be used in `ffnn.h`, whose inputs go up to 255.
- The AIs of the roster, 4 moves each: legal moves for all but `intuitive` (below).

## The GPU without libtorch (done on the Mac)

`nnue/resnet_onnx.h`: the backend `"onnx"` (ONNX Runtime 1.32, official binaries downloaded by
CMake; `-DYOLAH_APP_ONNX=OFF` to do without). Used when libtorch is not. Device `"auto"`: CoreML,
CUDA, DirectML, else the CPU. Roster: `"onnx overrides"`, applied to the ResNet only if its
`.onnx` file exists (otherwise the CPU backend and its `.bin`).

The weights are not in the repository (`git lfs pull` for the `.pt`, then, with the Python packages
torch, numpy, tqdm and onnx):

```
cd nnue && python3 resnet_export.py --no-ts --onnx        # also rewrites the tracked .test.bin
python3 resnet_export.py ../models/resnet_ft_512.ts        # a .ts (torch 2.8; torch 2.16 no longer reads them)
```

Measured on the M5 Max, ResNet 256x30, against the PyTorch vectors of the repository
(`.test.bin`: value within 1e-6, logits within 2e-5, the same best moves):

| | positions/s, batch 64 |
|---|---|
| CoreML, GPU | 4 386 |
| CoreML, Neural Engine | 246 |
| ONNX Runtime, CPU | 166 |
| `ResNetCPU` (Eigen) | 204 |

The MCTS makes about 4 300 simulations/s (2 threads, batch 64).

**A bug found on the way**: `select_child` (`player/alphazero_mcts.cpp`) started from −∞, which
`-ffast-math` excludes. Compiled by clang, the search then followed the same path for the whole
batch and played badly, with no error. Now `lowest()`, and `-fno-finite-math-only` with clang.

`intuitive` (ResNet 512x30, `models/resnet_ft_512.ts` in Git LFS, exported as above): same best
moves as PyTorch on 32 positions (value within 3e-6, logits within 3e-4); 207 positions/s one by
one, 1,269 in batches of 64; 4 s to load.

The official binaries of ONNX Runtime send usage data to Microsoft by default: `resnet_onnx.cpp`
sets `ORT_DISABLE_TELEMETRY` before `main`.

## The macOS package (done)

`app/package_macos.sh` writes `app/build-macos/dist/Yolah.app` and its `.dmg`, for macOS 14 or later (that of ONNX
Runtime's binary; OpenMP is conda-forge's, Homebrew's being for the macOS of the machine that builds): the libraries in
`Contents/Frameworks`, the assets (without `cards`), the configurations of the roster and their
networks in `Contents/Resources`, an ad hoc signature. The icon: `app/packaging/icon.py`.
The application writes into its assets (puzzles, themes...): packaged, it works on a copy in
`~/Library/Application Support/Yolah/YolahApp/assets` (`user_assets`), updated when the package
changes, except the files modified since. Tested with the repository and Homebrew unreadable.

## Windows (done)

Visual Studio 2022 with its "C++ Clang tools for Windows" (clang-cl), vcpkg's Boost
(`x64-windows-static-md`). From the "x64 Native Tools" prompt:

```
cmake -S app -B app/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl ^
  -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows-static-md -DYOLAH_APP_TORCH=OFF -DYOLAH_PORTABLE=ON
cmake --build app/build
python app/package_windows.py app/build
iscc /DVersion=0.1 /DSource=C:\Yolah\app\build\dist\Yolah app\packaging\yolah.iss
```

- The folder `app/build/dist/Yolah` runs without installation; `Yolah-<version>-Setup.exe` (Inno
  Setup 6) installs it for the current user. No signature: SmartScreen warns.
- Found on the way: `std::aligned_alloc` absent (`misc/aligned.h`); `tellg` wrong in text mode (the
  networks are read in binary); Visual Studio's `libomp140` not redistributable (LLVM's instead).
- Checked: the deck prototype gives the 100 games of Linux; the AIs of the roster play a few moves,
  a whole game (random, nnue193); the silent installation and removal.

## Linux (AppImage, done)

`app/package_linux.sh` (podman or docker; `JOBS=2` by default) builds in AlmaLinux 9 and writes
`app/build-linux/dist/Yolah-<version>-x86_64.AppImage`: glibc 2.34 or later, AVX2. Tried in a bare
Debian 12, without a GPU, and on Linux Mint 21.1 with a GPU (below).

- The three networks must exist before (`nnue/cnn_resnet_256x30_value_policy.{bin,onnx}`,
  `models/resnet_ft_512.onnx`): otherwise `package_content.py` stops with `missing:`, but only
  after the whole build (the build stays in `app/build-linux`, the next run is incremental).
  On a Linux without git-lfs nor torch (about 2 minutes, besides the downloads):

  ```
  # git-lfs: the binary of its GitHub release in ~/.local/bin, then
  git lfs install --local
  git lfs pull --include="nnue/cnn_resnet_256x30_value_policy.pt,models/resnet_ft_512.ts"
  python3 -m venv VENV && VENV/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
  VENV/bin/pip install onnx numpy tqdm
  cd nnue && VENV/bin/python resnet_export.py --no-ts --onnx && VENV/bin/python resnet_export.py ../models/resnet_ft_512.ts
  ```

  torch 2.8 because of the `.ts` (above); the CPU build is enough. The `.test.bin` written again is
  the same as the tracked one.
- With docker (not rootless podman), `app/build-linux` belongs to root: `sudo` to delete it.
- The AppImage: 1 158 MB (938 without OpenVINO), plus its `Yolah.AppDir` next to it (about 2 GB on the disk in all).
- `--screenshot` writes a BMP whatever the extension (`SDL_SaveBMP`).

## The GPU on Windows and Linux: WebGPU

ONNX Runtime's WebGPU plugin (Microsoft, 7 to 18 MB, downloaded by CMake) next to the executable:
Direct3D 12 or Vulkan, any GPU. `onnx_check NETWORK.onnx DEVICE [VECTORS.test.bin]` (target
`onnx_check`) measures a device. RTX 3080, Windows, two efficiency cores:

| | 1 | 16 | 64 | against PyTorch |
|---|---|---|---|---|
| ResNet 256x30, positions/s by batch | 88 | 1 089 | 1 671 | same best moves, logits within 2e-5 |
| ResNet 512x30 (`intuitive`) | 47 | 406 | 457 | |

Without a GPU, the ResNet keeps its `.bin` (`nn::onnx_gpu`). ONNX Runtime 1.27 and later have no
CUDA 12 build, and CUDA 13 no longer supports Pascal (Quadro P4200): hence WebGPU, not CUDA, in the
packages.

Linux, Vulkan: the AppImage on Linux Mint 21.1, Quadro P4200 (Pascal), NVIDIA driver 580.196.
Full games dev against resnet and intuitive against mcts_nnue (`--scene game --screenshot`): the
ResNet on the GPU (583 MiB used by the process, MCTS ResNet 0.3 s a move). Dawn prints twice
`max...BuffersPerPipelineLayout artificially reduced from 1000000 to 16`: harmless.

Core Ultra 7 268V (Arc 140V), Kali, Mesa 26.1.6, the AppImage built there with rootless podman:
`.test.bin` value within 4e-7, logits within 2e-5, same best moves. Full games dev against resnet
and intuitive against mcts_nnue. Positions/s by batch:

| | 1 | 16 | 64 | 128 |
|---|---|---|---|---|
| ResNet 256x30, Arc 140V | 21 | 115 | 151 | 161 |
| ResNet 256x30, ONNX Runtime, CPU | 89 | 99 | 106 | |
| ResNet 512x30, Arc 140V | 11 | 31 | 35 | |

- The GPU ran at about 1 300 MHz of 2 000 under this load, limited by peak power (`reason_pl4`),
  not by temperature (45 °C).
- A batch of 64 takes 0.42 s here: with a budget of 0.5 s a move, MCTS ResNet was seen thinking for
  1.0 s (another game on the GPU at the same time). A smaller batch would suit the slow GPUs.
- `onnx_check` evaluates 1 024 positions per batch size: more than a minute on this GPU.
- Outside the AppImage, the binaries of `app/build-linux` need its `libtbb.so.2`:
  `LD_LIBRARY_PATH=app/build-linux/dist/Yolah.AppDir/yolah`.

## Intel: OpenVINO (Linux)

`nnue/openvino.h`, `app/openvino.cmake` (`-DYOLAH_OPENVINO=ON`, set by `package_linux.sh`; off otherwise).
Nothing to install: the AppImage holds the plugin and Intel's OpenCL and NPU drivers (official releases,
MIT or Apache 2.0). The kernel and the firmware are the system's.

- **With an NVIDIA or AMD card, nothing changes**: OpenVINO is used only when every display adapter of
  the PCI bus is Intel's. Checked with a simulated NVIDIA card: no file of `openvino/` opened, WebGPU.
- "auto" tries `openvino-gpu`, `openvino-npu`, then WebGPU and the processor. Each network is first tried
  in another process (16 positions against the processor: value within 0.05, logits within 0.5). Hence,
  on the Core Ultra 7 268V: `resnet` on the GPU (2 247 positions/s, WebGPU 161), `intuitive` on the NPU
  (180, WebGPU 35), its half precision on the GPU being refused.
- The answers are kept in `~/.cache/yolah/openvino-trials` (delete it to try again), until the application,
  the network or the kernel changes. First load of `intuitive`: 9.5 s, then 2.1 s.
- `YOLAH_OPENVINO=0` turns it off.
- The drivers want glibc 2.38 (Ubuntu 24.04, Debian 13). Debian 12 and AlmaLinux 9, in containers: not
  loaded, no error. An OpenCL driver that aborts: WebGPU.
- The NPU's loader and its layers must have the same version: ours are loaded first.
- Full games with the AppImage: dev against resnet, intuitive against mcts_nnue.

## To do

1. ~~On Linux: build again and compare the games.~~ Done (WSL2, GCC, after the Mac's commits):
   - the deck prototype, `-march=native` and `-march=x86-64-v3`: the same 100 games as the
     reference (columns 1 to 11; 17 970 200 nodes, as on the Mac);
   - the application with libtorch (CUDA): builds; full games dev against resnet, mcts_nnue
     against intuitive (ResNet 512 on the GPU), nnue193 against features (`--scene game
     --screenshot`);
   - the application with `-DYOLAH_APP_TORCH=OFF -DYOLAH_PORTABLE=ON`: ONNX Runtime downloaded
     and linked; a full game dev against resnet (no `.onnx` exported here: the CPU backend).
   - after 1d8f8cf: both builds again, and every AI of the roster plays a few legal moves (random,
     beginner, monte_carlo, basic_minmax, mcts, minmax, features, mcts_nnue, intuitive, nnue193,
     dev, solver, resnet, baby).
2. CUDA (`-DYOLAH_APP_TORCH=OFF -DYOLAH_ONNX_CUDA=ON`): run on Linux (WSL2, RTX 3080, driver 610).
   The CUDA 13 libraries from pip (`nvidia-cuda-runtime`, `nvidia-cublas`, `nvidia-cudnn-cu13`,
   `nvidia-cufft`, `nvidia-curand`) on `LD_LIBRARY_PATH`. ResNet 256x30 against its `.test.bin`:

   | | value error | logit error | best moves | positions/s, batch 64 | batch 256 |
   |---|---|---|---|---|---|
   | CUDA (TF32, the default) | 6e-3 | 2e-2 | same | 3 713 | 4 423 |
   | CUDA, `NVIDIA_TF32_OVERRIDE=0` | 3e-6 | 2e-5 | same | 2 697 | 3 495 |
   | ONNX Runtime, CPU | 4e-7 | 1e-5 | same | 17 | |

   On Ampere and later, cuDNN computes the convolutions in TF32 by default: errors of the order
   of libtorch's fp16, within 2e-3 only without it (`use_tf32 = 0` in the CUDA provider's options
   would make it exact; the speed is that of the M5 Max either way). A full game in the
   application, dev against resnet, with the `.onnx` next to the weights.
   On WSL, libraries of a Linux driver (580) in `/lib/x86_64-linux-gnu` made the PTX JIT crash at
   the first `cudaMalloc`; the WSL driver's folder (`/usr/lib/wsl/drivers/nv_dispig...`) first on
   `LD_LIBRARY_PATH` avoids them. The packaged application should not depend on that.
   DirectML: written, never run; WebGPU replaces it.
3. The packages built by GitHub Actions: `.github/workflows/packages.yml` is written; **never run on GitHub
   yet**. By hand (Actions, "packages", Run workflow) or by a tag `v<APP_VERSION>`, which also makes a
   draft release, to be published by hand; the site will link to its files.
   - The job `networks` converts the networks of Git LFS (712 MB of its bandwidth) and caches them.
   - Each system then builds, plays a game dev against resnet in the package itself and keeps the
     picture; macOS and Windows also compare the ResNet with the `.test.bin`.
   - Run on the Mac, in a clone with the same partial checkout: the conversion and the macOS job.
   To other Macs: an Apple Developer identity and a notarization, or the user must allow the
   application by hand; perhaps without the 512 network (567 MB of the 828).
4. The site (GitHub Pages: the book with Quarto, the application, donations).
5. ~~The NPU of the Core Ultra, against its GPU.~~ Done on Linux (above, "Intel: OpenVINO"). Windows: not
   tried. The measurements that led to it:
   Tried with OpenVINO alone (Python, 2026.5.1: the table), then through ONNX Runtime 1.32 and the
   plugin 1.9.0 (below).
   Core Ultra 7 268V, Linux 7.0, Intel's driver 1.39.1 (the Ubuntu 24.04 build: the 26.04 one wants
   glibc 2.43) unpacked in a folder, `ZE_ENABLE_ALT_DRIVERS=.../libze_intel_npu.so` and the folder on
   `LD_LIBRARY_PATH`; the firmware of the system (November 2025), older than the driver.

   | ResNet 256x30, by batch | 1 | 16 | 32 | 64 |
   |---|---|---|---|---|
   | positions/s | 1 233 | 1 165 | 1 229 | 1 438 |
   | compilation, the first time | 0.7 s | 8 s | 19 s | 49 s |

   - Batches of 1, 16 and 32: value within 4e-3, logits within 8e-2 (fp16), same best moves as
     PyTorch. 64: the speed only.
   - **Batches of 2, 4 and 8 are wrong, with no error**: only the first position of each batch is
     right. Cause unknown (compiler, or the older firmware). One position at a time is as fast.
   - ResNet 512x30: 183 positions/s one by one, same best moves as OpenVINO on the CPU (logits within 0.3);
     a batch of 16 does not compile.
   - Through ONNX Runtime's plugin: the same on the NPU (256x30: 1 239 to 1 318 one by one, 8 still wrong;
     512x30: 186).

   **OpenVINO on the Arc 140V (the same plugin) is 14 times faster than WebGPU.** ResNet 256x30, fp16: value within 3e-3,
   logits within 8e-2, same best moves as PyTorch, every batch size tried (1 to 64) right, less than
   1.2 s to load. Positions/s by batch, plugin in ONNX Runtime:

   | | 1 | 8 | 16 | 32 | 64 |
   |---|---|---|---|---|---|
   | ResNet 256x30 | 483 | 891 | 2 261 | 2 246 | 2 255 |
   | ResNet 512x30 | 116 | | 577 | | 569 |

   **ResNet 512x30 in fp16 on the Arc: not accurate.** Against OpenVINO on the CPU, 32 positions: the same
   best legal moves and the value within 1e-2, but logits off by up to 7.9 on legal moves (42 on the others).
   In fp32 (`INFERENCE_PRECISION_HINT`, OpenVINO alone): logits within 1e-4, 77 positions/s in batches of 16
   (WebGPU: 31). The NPU, also fp16, stays within 0.3.

   It needs Intel's OpenCL driver on the machine (`intel-opencl-icd`); without it, the plugin does not
   list the GPU. Intel's 26.44.40734.8 (GitHub) works; **Debian's 26.27.39122.14-1 aborts the
   process** at `clGetPlatformIDs`, before any exception can be caught, whatever the device asked for:
   hence the trial in another process, and our own drivers.
6. ~~The AppImage with OpenVINO (1 158 MB) on a real Linux machine with an NVIDIA card.~~ Done: Linux Mint
   21.1, Quadro P4200 alone on the PCI bus, driver 580.196. Under `strace` (through `Yolah.AppDir/AppRun`:
   the AppImage itself cannot be mounted under `strace`, `fusermount` losing its setuid), no file of
   `openvino/` opened, no trial process, no `~/.cache/yolah/openvino-trials`; the WebGPU plugin and NVIDIA's
   Vulkan. The `intel` files that are opened are the system's Vulkan ICDs, listed by the loader. Full game
   intuitive against mcts_nnue: 583 MiB on the GPU, as with the AppImage before; dev against resnet: legal
   moves up to the 26th (600 frames under `strace`).
