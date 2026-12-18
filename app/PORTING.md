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
- The AIs of the roster, 4 moves each: legal moves for all but two. `resnet` was not tested: its
  weights (`nnue/cnn_resnet_256x30_value_policy.bin`) are exported from a `.pt` kept in Git LFS,
  not downloaded on this Mac. `intuitive` needs libtorch.

## To do

1. On Linux: build again and compare the games (the files changed on the Mac were only checked to
   compile for x86-64-v3 with clang, not run).
2. On the Mac: the ResNet, with its weights (`git lfs pull`, then `nnue/resnet_export.py`).
3. The GPU (ONNX Runtime: CoreML on macOS, DirectML on Windows, CUDA on Linux, the CPU otherwise,
   instead of libtorch).
4. The packages (`.dmg`, Windows installer, AppImage) built by GitHub Actions. For the `.dmg`:
   `libomp.dylib` (Homebrew) and `libSDL3` must go into the bundle, and the assets, `config/` and
   the networks too (today their paths are those of the repository).
5. The site (GitHub Pages: the book with Quarto, the application, donations).
