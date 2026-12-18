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

## To do on the Mac (Apple Silicon)

1. Dependencies: `brew install cmake ninja libomp boost`. Apple clang has no OpenMP of its own;
   CMake may need `-DOpenMP_ROOT=$(brew --prefix libomp)`.
2. Build:
   ```
   cmake -S app -B app/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DYOLAH_APP_TORCH=OFF
   cmake --build app/build
   ./app/build/yolah_app
   ```
3. Fix what does not compile with clang/libc++ on macOS (GCC-only builtins or headers,
   `malloc.h` is already behind `__linux__`).
4. Check the NNUE with NEON against x86: the same games (the deck prototype's
   `duel --games`, see `tmp/deck/README.md`, compared with a file made on Linux), and the speed.
5. Then: the GPU (ONNX Runtime: CoreML on macOS, DirectML on Windows, CUDA on Linux, the CPU
   otherwise, instead of libtorch), the packages (`.dmg`, Windows installer, AppImage) built by
   GitHub Actions, and the site (GitHub Pages: the book with Quarto, the application, donations).
