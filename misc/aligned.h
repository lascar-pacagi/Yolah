#ifndef YOLAH_ALIGNED_H
#define YOLAH_ALIGNED_H
// Aligned memory. The C++ library of Microsoft has no std::aligned_alloc, and what _aligned_malloc
// returns must not go to free: each block of yolah_aligned_alloc goes to yolah_aligned_free.
// Elsewhere, aligned_alloc and free themselves.
#include <cstddef>
#include <cstdlib>
#ifdef _WIN32
#include <malloc.h>
#endif

inline void* yolah_aligned_alloc(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return std::aligned_alloc(alignment, size);
#endif
}

inline void yolah_aligned_free(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

#endif
