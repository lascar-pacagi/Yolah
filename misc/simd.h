#ifndef YOLAH_SIMD_H
#define YOLAH_SIMD_H
// The x86 intrinsics (AVX2) of the networks. On x86 this is <immintrin.h> itself: the engine is
// compiled exactly as before. Elsewhere (ARM: Apple Silicon...), SIMDe (header-only, MIT,
// https://github.com/simd-everywhere/simde) implements the same intrinsics with NEON or plain C,
// under their usual names.
// YOLAH_FORCE_SIMDE: SIMDe on x86 too, in plain C (SIMDE_NO_NATIVE), to test it against AVX2.
#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && !defined(YOLAH_FORCE_SIMDE)
#include <immintrin.h>
#else
#ifdef YOLAH_FORCE_SIMDE
#define SIMDE_NO_NATIVE
#endif
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#endif
#endif
