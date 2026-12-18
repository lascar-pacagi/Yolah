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
#include <cstdint>
// BMI2, not in SIMDe's AVX2 header: the bits of x under the mask, packed to the right.
static inline uint64_t yolah_pext_u64(uint64_t x, uint64_t mask) {
    uint64_t r = 0;
    for (uint64_t bit = 1; mask; mask &= mask - 1, bit <<= 1)
        if (x & mask & -mask) r |= bit;
    return r;
}
#define _pext_u64 yolah_pext_u64
// acc + the sums of 4 products a · b (int8) in each int32 lane, with one SDOT per half, instead of
// the emulation of maddubs + madd. Only for a in [0, 127] (here the activations, in [0, 64]): SDOT
// reads a as signed. Then the sums are exact, those of maddubs + madd (which cannot saturate: 2 · 64 · 127).
#if defined(__ARM_FEATURE_DOTPROD) && !defined(YOLAH_FORCE_SIMDE)
#define YOLAH_SDOT
static inline __m256i yolah_sdot(__m256i acc, __m256i a, __m256i b) {
    simde__m256i_private s = simde__m256i_to_private(acc);
    const simde__m256i_private x = simde__m256i_to_private(a), y = simde__m256i_to_private(b);
    for (int i = 0; i < 2; i++)
        s.m128i_private[i].neon_i32 = vdotq_s32(s.m128i_private[i].neon_i32, x.m128i_private[i].neon_i8, y.m128i_private[i].neon_i8);
    return simde__m256i_from_private(s);
}
#endif
#endif
#endif
