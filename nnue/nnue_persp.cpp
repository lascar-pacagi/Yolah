#include "nnue_persp.h"
#include <cmath>
#include <fstream>
#include "../misc/simd.h"   // <immintrin.h> on x86, SIMDe elsewhere
#include <stdexcept>
#include "sparse_matvec.h"
#include "space_features.h"
#include <vector>

// The int8 kernels are those of nnue_quantized.cpp: activations in [0, 64]
// (scale 64), int8 weights, int32 sums shifted back by 6 and clamped.
static constexpr int16_t FACTOR = 64;
static constexpr int SHIFT = 6;

static inline __m128i convert_8x32_to_8x8(__m256i input32) {
    __m128i lo = _mm256_castsi256_si128(input32);
    __m128i hi = _mm256_extracti128_si256(input32, 1);
    __m128i packed16 = _mm_packs_epi32(lo, hi);
    return _mm_packs_epi16(packed16, _mm_setzero_si128());
}

static inline __m256i m256_haddx8(__m256i sum0, __m256i sum1, __m256i sum2, __m256i sum3,
                                  __m256i sum4, __m256i sum5, __m256i sum6, __m256i sum7, __m256i bias) {
    sum0 = _mm256_hadd_epi32(sum0, sum1);
    sum2 = _mm256_hadd_epi32(sum2, sum3);
    sum4 = _mm256_hadd_epi32(sum4, sum5);
    sum6 = _mm256_hadd_epi32(sum6, sum7);
    sum0 = _mm256_hadd_epi32(sum0, sum2);
    sum4 = _mm256_hadd_epi32(sum4, sum6);
    __m128i lo0 = _mm256_castsi256_si128(sum0);
    __m128i hi0 = _mm256_extracti128_si256(sum0, 1);
    __m128i lo1 = _mm256_castsi256_si128(sum4);
    __m128i hi1 = _mm256_extracti128_si256(sum4, 1);
    __m128i res0 = _mm_add_epi32(_mm_add_epi32(lo0, hi0), _mm256_castsi256_si128(bias));
    __m128i res1 = _mm_add_epi32(_mm_add_epi32(lo1, hi1), _mm256_extracti128_si256(bias, 1));
    return _mm256_set_m128i(res1, res0);
}

static inline void dot_accumulate(__m256i& acc, __m256i a, __m256i b) {
#if defined (USE_VNNI)
    acc = _mm256_dpbusd_epi32(acc, a, b);
#elif defined (YOLAH_SDOT)
    acc = yolah_sdot(acc, a, b);
#else
    __m256i product0 = _mm256_maddubs_epi16(a, b);
    product0 = _mm256_madd_epi16(product0, _mm256_set1_epi16(1));
    acc = _mm256_add_epi32(acc, product0);
#endif
}

// c (m int8 in [0, 64]) = clamp((a (m × n int8, row-major) · b (n int8 in [0, 64]) + bias) >> 6)
template<int m, int n>
static inline void matvec(const int8_t* __restrict__ a, const int8_t* __restrict__ b, int8_t* __restrict__ c,
                          const int16_t* __restrict__ bias) {
    constexpr int register_width = 256 / 8;
    constexpr int num_in_chunks = n / register_width;
    constexpr int num_out_chunks = m / 8;
    const __m256i zero = _mm256_setzero_si256();
    const __m256i factor = _mm256_set1_epi32(FACTOR);
    for (int i = 0; i < num_out_chunks; ++i) {
        __m256i sum[8];
        for (int r = 0; r < 8; r++) sum[r] = _mm256_setzero_si256();
        for (int j = 0; j < num_in_chunks; ++j) {
            const __m256i in = _mm256_load_si256((const __m256i*)&b[j * register_width]);
            for (int r = 0; r < 8; r++)
                dot_accumulate(sum[r], in, _mm256_load_si256((const __m256i*)&a[(i * 8 + r) * n + j * register_width]));
        }
        const __m256i _bias = _mm256_cvtepi16_epi32(_mm_load_si128((const __m128i*)&bias[i * 8]));
        __m256i outval = m256_haddx8(sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7], _bias);
        outval = _mm256_srai_epi32(outval, SHIFT);
        outval = _mm256_min_epi32(_mm256_max_epi32(outval, zero), factor);
        _mm_storel_epi64((__m128i*)&c[i * 8], convert_8x32_to_8x8(outval));
    }
}

template<typename T>
static T* aligned_array(size_t n) {
    const size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
    T* p = (T*)yolah_aligned_alloc(64, bytes);
    if (!p) throw std::bad_alloc();
    memset(p, 0, bytes);
    return p;
}

NNUE_Persp::~NNUE_Persp() {
    yolah_aligned_free(input_to_h1); yolah_aligned_free(h1_bias);
    yolah_aligned_free(h1_to_h2); yolah_aligned_free(h1_to_h2_sparse); yolah_aligned_free(h2_bias); yolah_aligned_free(h2_to_h3); yolah_aligned_free(h3_bias); yolah_aligned_free(value_weight); yolah_aligned_free(value_bias);
    yolah_aligned_free(direct);
}

bool NNUE_Persp::is_persp_file(const std::string& filename) {
    std::ifstream ifs(filename);
    std::string tag;
    return (ifs >> tag) && (tag == "PERSP" || tag == "PERSPS" || tag == "PERSPC");
}

// "W\n<rows>\n<cols>\n" + the values row by row, as written by export_value_nets.py.
template<typename T>
static void read_matrix(std::ifstream& ifs, int rows, int cols, T* out, bool transpose, const std::string& what) {
    std::string type;
    int m, n;
    if (!(ifs >> type >> m >> n) || type != "W" || m != rows || n != cols)
        throw std::runtime_error("NNUE_Persp: bad matrix " + what);
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            double v;
            ifs >> v;
            if (transpose) out[j * rows + i] = T(v);
            else           out[i * cols + j] = T(v);
        }
}

template<typename T>
static void read_bias(std::ifstream& ifs, int size, T* out, const std::string& what) {
    std::string type;
    int n;
    if (!(ifs >> type >> n) || type != "B" || n != size) throw std::runtime_error("NNUE_Persp: bad bias " + what);
    for (int i = 0; i < size; i++) {
        double v;
        ifs >> v;
        out[i] = T(v);
    }
}

void NNUE_Persp::load(const std::string& filename) {
    std::ifstream ifs(filename);
    std::string tag;
    int l1, l2, l3, t;
    if (!(ifs >> tag >> k >> t >> l1 >> l2 >> l3) || (tag != "PERSP" && tag != "PERSPS" && tag != "PERSPC"))
        throw std::runtime_error("NNUE_Persp: " + filename + " is not a PERSP weights file");
    if ((l1 != H1_SIZE && l1 != H1_SMALL && l1 != H1_LARGE) || l2 != H2_SIZE || l3 != H3_SIZE || k < 1)
        throw std::runtime_error("NNUE_Persp: unsupported sizes in " + filename);
    n_space = 0;
    space_groups = 0;
    if (tag == "PERSPS") {          // a mask of the 16 first columns
        uint32_t mask;
        if (!(ifs >> mask)) throw std::runtime_error("NNUE_Persp: no space mask in " + filename);
        for (int i = 0; i < space::NB; i++) if (mask >> i & 1) space_cols[n_space++] = i;
    } else if (tag == "PERSPC") {   // the number of columns, then the columns
        if (!(ifs >> n_space) || n_space < 1 || n_space > space::NB_ALL)
            throw std::runtime_error("NNUE_Persp: bad number of space columns in " + filename);
        for (int j = 0; j < n_space; j++)
            if (!(ifs >> space_cols[j]) || space_cols[j] < 0 || space_cols[j] >= space::NB_ALL)
                throw std::runtime_error("NNUE_Persp: bad space column in " + filename);
    }
    for (int j = 0; j < n_space; j++) space_groups |= 1u << space::group_of(space_cols[j]);
    them = t != 0;
    h1_size = l1;
    h2_inputs = them ? 2 * h1_size : h1_size;
    h2_stride = h2_inputs + (n_space + 31) / 32 * 32;
    // fc1 is stored (out, in) by PyTorch: transposed into one row per input. Its
    // rows / l1 = the number of sets by phase, set b = rows b · l1 … (b · l1 + l1 − 1).
    {
        std::string type;
        int m, n;
        if (!(ifs >> type >> m >> n) || type != "W" || n != INPUT_SIZE || m % h1_size != 0
                || m / h1_size < 1 || m / h1_size > MAX_FC1_BUCKETS)
            throw std::runtime_error("NNUE_Persp: bad matrix fc1 in " + filename);
        fc1_buckets = m / h1_size;
        yolah_aligned_free(input_to_h1); yolah_aligned_free(h1_bias);
        input_to_h1 = aligned_array<int8_t>(size_t(fc1_buckets) * INPUT_SIZE * h1_size);
        h1_bias = aligned_array<int16_t>(size_t(fc1_buckets) * h1_size);
        for (int i = 0; i < m; i++) {
            int8_t* set = input_to_h1 + size_t(i / h1_size) * INPUT_SIZE * h1_size;
            for (int j = 0; j < INPUT_SIZE; j++) {
                double v;
                ifs >> v;
                set[j * h1_size + i % h1_size] = int8_t(v);
            }
        }
        read_bias(ifs, m, h1_bias, "fc1");
    }
    h1_to_h2 = aligned_array<int8_t>(size_t(k) * H2_SIZE * h2_stride);
    h2_bias = aligned_array<int16_t>(size_t(k) * H2_SIZE);
    h2_to_h3 = aligned_array<int8_t>(size_t(k) * H3_SIZE * H2_SIZE);
    h3_bias = aligned_array<int16_t>(size_t(k) * H3_SIZE);
    value_weight = aligned_array<float>(size_t(k) * H3_SIZE);
    value_bias = aligned_array<float>(k);
    {   // fc2: h2_inputs + n_space columns in the file, h2_stride in memory (zero padding)
        const int cols = h2_inputs + n_space;
        std::vector<int8_t> tmp(size_t(k) * H2_SIZE * cols);
        read_matrix(ifs, k * H2_SIZE, cols, tmp.data(), false, "fc2");
        for (int r = 0; r < k * H2_SIZE; r++)
            std::memcpy(h1_to_h2 + size_t(r) * h2_stride, tmp.data() + size_t(r) * cols, cols);
    }
    read_bias(ifs, k * H2_SIZE, h2_bias, "fc2");
    h1_to_h2_sparse = aligned_array<int8_t>(size_t(k) * H2_SIZE * h2_stride);
    for (int b = 0; b < k; b++)
        sparse_nnue::layout(h1_to_h2 + size_t(b) * H2_SIZE * h2_stride, H2_SIZE, h2_stride,
                            h1_to_h2_sparse + size_t(b) * H2_SIZE * h2_stride);
    for (int b = 0; b < k; b++) {
        read_matrix(ifs, H3_SIZE, H2_SIZE, h2_to_h3 + b * H3_SIZE * H2_SIZE, false, "w3");
        read_bias(ifs, H3_SIZE, h3_bias + b * H3_SIZE, "b3");
    }
    read_matrix(ifs, k, H3_SIZE, value_weight, false, "w4");
    read_bias(ifs, k, value_bias, "b4");
    if (!ifs) throw std::runtime_error("NNUE_Persp: cannot read " + filename);
    yolah_aligned_free(direct);
    direct = nullptr;
    if (std::string section; ifs >> section) {      // optional sections after the value heads
        if (section != "DIRECT" || n_space == 0)
            throw std::runtime_error("NNUE_Persp: unexpected \"" + section + "\" in " + filename);
        direct = aligned_array<float>(size_t(k) * n_space);
        read_matrix(ifs, k, n_space, direct, false, "direct");
        if (!ifs) throw std::runtime_error("NNUE_Persp: cannot read the direct path of " + filename);
    }
}

// pos = black, white, holes. Also writes the position after the values.
template<int H>
void NNUE_Persp::init_n(const uint64_t* pos, int16_t* acc) const {
    const uint64_t pieces[2] = { pos[0], pos[1] };
    const uint64_t holes = pos[2];
    const int set = fc1_bucket(holes);
    const int8_t* w1 = input_to_h1 + size_t(set) * INPUT_SIZE * H;
    const int16_t* b1 = h1_bias + set * H;
    for (int v : { Yolah::BLACK, Yolah::WHITE }) {
        int16_t* a = acc + v * H;
        for (int j = 0; j < H; j++) a[j] = b1[j];
        auto add = [&](uint64_t bb, int plane) {
            for (; bb; bb &= bb - 1) {
                const int8_t* w = w1 + (plane + row(v, std::countr_zero(bb))) * H;
                for (int j = 0; j < H; j++) a[j] += w[j];
            }
        };
        add(pieces[v], 0);          // mine
        add(pieces[1 - v], 64);     // his
        add(holes, 128);
    }
    uint64_t* p = position_of(acc);
    p[0] = pos[0]; p[1] = pos[1]; p[2] = pos[2];
}

void NNUE_Persp::init(const Yolah& yolah, int16_t* acc) const {
    const uint64_t pos[3] = { yolah.bitboard(Yolah::BLACK), yolah.bitboard(Yolah::WHITE), yolah.empty_bitboard() };
    if (h1_size == H1_SMALL) init_n<H1_SMALL>(pos, acc);
    else if (h1_size == H1_LARGE) init_n<H1_LARGE>(pos, acc);
    else init_n<H1_SIZE>(pos, acc);
}

// The position after the move m by `player` (SIGN = 1) or before it (SIGN = −1:
// undo; `pos` is then the position after m): the piece goes from → to, from
// becomes a hole.
template<int SIGN>
static inline void move_position(const uint64_t* in, uint64_t* out, uint8_t player, Move m) {
    const uint64_t from = uint64_t(1) << m.from_sq(), to = uint64_t(1) << m.to_sq();
    out[0] = in[0]; out[1] = in[1];
    out[player == Yolah::BLACK ? 0 : 1] ^= from | to;
    out[2] = SIGN > 0 ? in[2] | from : in[2] & ~from;
}

template<int H>
void NNUE_Persp::refresh_n(const uint64_t* pos, int16_t* out, RefreshCache* cache) const {
    if (!cache) { init_n<H>(pos, out); return; }
    const int set = fc1_bucket(pos[2]);
    int16_t* e = cache->entries[set].acc;
    if (!cache->valid[set]) {
        init_n<H>(pos, e);
        cache->valid[set] = true;
    } else {
        const uint64_t* old = position_of(e);
        const int8_t* w1 = input_to_h1 + size_t(set) * INPUT_SIZE * H;
        for (int v : { Yolah::BLACK, Yolah::WHITE }) {
            int16_t* a = e + v * H;
            // rows of view v: mine (colour v) 0, his 64, holes 128
            const int planes[3] = { v == Yolah::BLACK ? 0 : 64, v == Yolah::BLACK ? 64 : 0, 128 };
            for (int c = 0; c < 3; c++) {
                for (uint64_t bb = old[c] & ~pos[c]; bb; bb &= bb - 1) {
                    const int8_t* w = w1 + (planes[c] + row(v, std::countr_zero(bb))) * H;
                    for (int j = 0; j < H; j++) a[j] -= w[j];
                }
                for (uint64_t bb = pos[c] & ~old[c]; bb; bb &= bb - 1) {
                    const int8_t* w = w1 + (planes[c] + row(v, std::countr_zero(bb))) * H;
                    for (int j = 0; j < H; j++) a[j] += w[j];
                }
            }
        }
        uint64_t* p = position_of(e);
        p[0] = pos[0]; p[1] = pos[1]; p[2] = pos[2];
    }
    if (out != e) {   // the values of this size and the position (not the whole room of the largest size)
        memcpy(out, e, 2 * H * sizeof(int16_t));
        memcpy(position_of(out), position_of(e), 3 * sizeof(uint64_t));
    }
}

template<int H>
void NNUE_Persp::update_n(const int16_t* __restrict in, int16_t* __restrict out, uint8_t player, Move m,
                          RefreshCache* cache) const {
    if (m == Move::none()) {        // a pass: no feature changes, only the view that value() reads
        memcpy(out, in, 2 * H * sizeof(int16_t));
        if (fc1_buckets > 1) memcpy(position_of(out), position_of(in), 3 * sizeof(uint64_t));
        return;
    }
    const int8_t* w1 = input_to_h1;
    if (fc1_buckets > 1) {          // the position follows; another set: from the position
        uint64_t pos[3];
        move_position<1>(position_of(in), pos, player, m);
        const int set = fc1_bucket(pos[2]);
        if (set != fc1_bucket(position_of(in)[2])) { refresh_n<H>(pos, out, cache); return; }
        memcpy(position_of(out), pos, sizeof pos);
        w1 += size_t(set) * INPUT_SIZE * H;
    }
    for (int v : { Yolah::BLACK, Yolah::WHITE }) {
        const int plane = v == player ? 0 : 64;
        const int from = row(v, m.from_sq()), to = row(v, m.to_sq());
        const int8_t* __restrict w_from = w1 + (plane + from) * H;
        const int8_t* __restrict w_to   = w1 + (plane + to) * H;
        const int8_t* __restrict w_hole = w1 + (128 + from) * H;
        const int16_t* __restrict a = in + v * H;
        int16_t* __restrict b = out + v * H;
        for (int j = 0; j < H; j++) b[j] = int16_t(a[j] - w_from[j] + w_to[j] + w_hole[j]);
    }
}

void NNUE_Persp::update(const int16_t* __restrict in, int16_t* __restrict out, uint8_t player, Move m,
                        RefreshCache* cache) const {
    if (h1_size == H1_SMALL) update_n<H1_SMALL>(in, out, player, m, cache);
    else if (h1_size == H1_LARGE) update_n<H1_LARGE>(in, out, player, m, cache);
    else update_n<H1_SIZE>(in, out, player, m, cache);
}

// play (SIGN = 1) or undo (SIGN = −1) the move m by `player`, in place.
template<int H, int SIGN>
void NNUE_Persp::play_n(uint8_t player, Move m, int16_t* acc, RefreshCache* cache) const {
    if (m == Move::none()) return;
    const int8_t* w1 = input_to_h1;
    if (fc1_buckets > 1) {          // the position follows; another set: from the position
        uint64_t pos[3];
        move_position<SIGN>(position_of(acc), pos, player, m);
        const int set = fc1_bucket(pos[2]);
        if (set != fc1_bucket(position_of(acc)[2])) { refresh_n<H>(pos, acc, cache); return; }
        memcpy(position_of(acc), pos, sizeof pos);
        w1 += size_t(set) * INPUT_SIZE * H;
    }
    for (int v : { Yolah::BLACK, Yolah::WHITE }) {
        const int plane = v == player ? 0 : 64;
        const int from = row(v, m.from_sq()), to = row(v, m.to_sq());
        const int8_t* w_from = w1 + (plane + from) * H;
        const int8_t* w_to   = w1 + (plane + to) * H;
        const int8_t* w_hole = w1 + (128 + from) * H;
        int16_t* a = acc + v * H;
        for (int j = 0; j < H; j++) a[j] += SIGN * (-w_from[j] + w_to[j] + w_hole[j]);
    }
}

void NNUE_Persp::play(uint8_t player, Move m, int16_t* acc, RefreshCache* cache) const {
    if (h1_size == H1_SMALL) play_n<H1_SMALL, 1>(player, m, acc, cache);
    else if (h1_size == H1_LARGE) play_n<H1_LARGE, 1>(player, m, acc, cache);
    else play_n<H1_SIZE, 1>(player, m, acc, cache);
}

void NNUE_Persp::undo(uint8_t player, Move m, int16_t* acc, RefreshCache* cache) const {
    if (h1_size == H1_SMALL) play_n<H1_SMALL, -1>(player, m, acc, cache);
    else if (h1_size == H1_LARGE) play_n<H1_LARGE, -1>(player, m, acc, cache);
    else play_n<H1_SIZE, -1>(player, m, acc, cache);
}

template<int H>
float NNUE_Persp::value_n(const int16_t* acc, const Yolah& yolah) const {
    const int stm = yolah.current_player();
    const int b = bucket(yolah);
    alignas(64) int8_t h1[2 * H1_MAX + MAX_SPACE];
    alignas(64) int8_t h2[H2_SIZE];
    alignas(64) int8_t h3[H3_SIZE];
    const int16_t* us = acc + stm * H;
    for (int i = 0; i < H; i++) { const int16_t v = us[i]; h1[i] = v <= 0 ? 0 : (v >= FACTOR ? FACTOR : v); }
    if (them) {
        const int16_t* other = acc + (1 - stm) * H;
        for (int i = 0; i < H; i++) { const int16_t v = other[i]; h1[H + i] = v <= 0 ? 0 : (v >= FACTOR ? FACTOR : v); }
    }
    float direct_sum = 0;   // the direct path: Σ_j direct[b][j] · feature_j / 64
    if (n_space) {
        // the space features, at scale 64 = their integer value (0..64)
        uint8_t f[space::NB_ALL];
        space::compute_groups(yolah.bitboard(stm), yolah.bitboard(1 - stm), yolah.free_squares(), f, space_groups);
        int8_t* s = h1 + h2_inputs;
        for (int j = 0; j < h2_stride - h2_inputs; j++) s[j] = j < n_space ? int8_t(f[space_cols[j]]) : 0;
        if (direct) {
            const float* d = direct + b * n_space;
            for (int j = 0; j < n_space; j++) direct_sum += d[j] * f[space_cols[j]];
            direct_sum /= FACTOR;
        }
    }
    const size_t off = size_t(b) * H2_SIZE * h2_stride;
    const int16_t* bias2 = h2_bias + b * H2_SIZE;
    auto fc2 = [&]<int N>() {
        if (sparse) sparse_nnue::matvec<H2_SIZE, N>(h1_to_h2_sparse + off, h1, h2, bias2);
        else matvec<H2_SIZE, N>(h1_to_h2 + off, h1, h2, bias2);
    };
    // h2_stride: h1 or 2 · h1, plus 0 to 96 space columns
    switch (h2_stride) {
        case H:          fc2.template operator()<H>(); break;
        case H + 32:     fc2.template operator()<H + 32>(); break;
        case H + 64:     fc2.template operator()<H + 64>(); break;
        case H + 96:     fc2.template operator()<H + 96>(); break;
        case 2 * H:      fc2.template operator()<2 * H>(); break;
        case 2 * H + 32: fc2.template operator()<2 * H + 32>(); break;
        case 2 * H + 64: fc2.template operator()<2 * H + 64>(); break;
        default:         fc2.template operator()<2 * H + 96>(); break;
    }
    matvec<H3_SIZE, H2_SIZE>(h2_to_h3 + b * H3_SIZE * H2_SIZE, h2, h3, h3_bias + b * H3_SIZE);
    const float* w = value_weight + b * H3_SIZE;
    float s = 0;
    for (int i = 0; i < H3_SIZE; i++) s += w[i] * h3[i];      // h3 at scale 64
    return std::tanh(s / FACTOR + value_bias[b] + direct_sum);
}

float NNUE_Persp::value(const int16_t* acc, const Yolah& yolah) const {
    return h1_size == H1_SMALL ? value_n<H1_SMALL>(acc, yolah)
         : h1_size == H1_LARGE ? value_n<H1_LARGE>(acc, yolah) : value_n<H1_SIZE>(acc, yolah);
}


// ── NNUE_PolicyHead ─────────────────────────────────────────────────────────

NNUE_PolicyHead::~NNUE_PolicyHead() { yolah_aligned_free(w1); yolah_aligned_free(b1); yolah_aligned_free(w2); }

void NNUE_PolicyHead::load(const std::string& filename) {
    std::ifstream ifs(filename);
    std::string tag;
    if (!(ifs >> tag >> them >> l1 >> hidden) || tag != "POLICYHEAD")
        throw std::runtime_error("NNUE_PolicyHead: " + filename + " is not a POLICYHEAD file");
    if ((l1 != NNUE_Persp::H1_SIZE && l1 != NNUE_Persp::H1_SMALL) || (hidden != 32 && hidden != 64 && hidden != 128))
        throw std::runtime_error("NNUE_PolicyHead: unsupported sizes in " + filename);
    inputs = l1 * (them ? 2 : 1);
    yolah_aligned_free(w1); yolah_aligned_free(b1); yolah_aligned_free(w2);
    w1 = aligned_array<int8_t>(size_t(hidden) * inputs);
    b1 = aligned_array<int16_t>(hidden);
    w2 = aligned_array<float>(size_t(128) * hidden);
    auto rd = [&](auto& v) { if (!(ifs >> v)) throw std::runtime_error("NNUE_PolicyHead: truncated " + filename); };
    for (size_t i = 0; i < size_t(hidden) * inputs; i++) { int v; rd(v); w1[i] = int8_t(v); }
    for (int i = 0; i < hidden; i++) { int v; rd(v); b1[i] = int16_t(v); }
    for (int i = 0; i < 128 * hidden; i++) rd(w2[i]);
    for (float& v : b2) rd(v);
    for (float& v : table) rd(v);
}

void NNUE_PolicyHead::eval(const int16_t* acc, int stm, float* from, float* to) const {
    alignas(64) int8_t h1[2 * NNUE_Persp::H1_SIZE];
    alignas(64) int8_t z[128];
    const int16_t* us = acc + stm * l1;
    for (int i = 0; i < l1; i++) { const int16_t v = us[i]; h1[i] = v <= 0 ? 0 : (v >= FACTOR ? FACTOR : v); }
    if (them) {
        const int16_t* other = acc + (1 - stm) * l1;
        for (int i = 0; i < l1; i++) { const int16_t v = other[i]; h1[l1 + i] = v <= 0 ? 0 : (v >= FACTOR ? FACTOR : v); }
    }
    auto run = [&]<int M>() {
        switch (inputs) {
            case 512:  matvec<M, 512>(w1, h1, z, b1); break;
            case 1024: matvec<M, 1024>(w1, h1, z, b1); break;
            default:   matvec<M, 2048>(w1, h1, z, b1); break;
        }
    };
    if (hidden == 32) run.template operator()<32>();
    else if (hidden == 64) run.template operator()<64>();
    else run.template operator()<128>();
    float zf[128];
    for (int k = 0; k < hidden; k++) zf[k] = float(z[k]);
    for (int j = 0; j < 128; j++) {
        const float* w = w2 + j * hidden;
        float sum = b2[j];
        for (int k = 0; k < hidden; k++) sum += w[k] * zf[k];
        (j < 64 ? from[j] : to[j - 64]) = sum;
    }
}
