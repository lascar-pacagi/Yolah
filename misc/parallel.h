#ifndef YOLAH_PARALLEL_H
#define YOLAH_PARALLEL_H
// The parallel for_each of the optimizers. std::execution::par_unseq where the library has it
// (libstdc++, MSVC: unchanged); otherwise (libc++, macOS) an OpenMP loop.
// f receives a reference to the element itself: the callers compute its index from its address.
#include <algorithm>
#include <iterator>
#include <version>
#ifdef __cpp_lib_execution
#include <execution>
#endif

template<typename It, typename F>
void parallel_for_each(It first, It last, F f) {
#ifdef __cpp_lib_execution
    std::for_each(std::execution::par_unseq, first, last, f);
#else
    const std::ptrdiff_t n = std::distance(first, last);
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t i = 0; i < n; i++) f(first[i]);
#endif
}

#endif
