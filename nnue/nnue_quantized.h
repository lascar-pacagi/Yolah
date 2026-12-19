#ifndef NNUE_QUANTIZED_H
#define NNUE_QUANTIZED_H
#include <cstddef>
#include <vector>
#include <tuple>
#include <utility>
#include "game.h"
#include <fstream>
#include <string>
#include <iomanip>
#include "../misc/aligned.h"

struct NNUE_Quantized {  
    // black positions + white positions + empty positions + turn 
    static constexpr int INPUT_SIZE = 64 + 64 + 64 + 1;
    static constexpr int OUTPUT_SIZE = 3;

    static constexpr int H1_SIZE = 1024;
    static constexpr int H2_SIZE = 64;
    static constexpr int H3_SIZE = 32;
    alignas(64) int16_t h1_bias[H1_SIZE];
    alignas(64) int8_t input_to_h1[INPUT_SIZE * H1_SIZE];
    alignas(64) int16_t h2_bias[H2_SIZE];
    alignas(64) int8_t h1_to_h2[H1_SIZE * H2_SIZE];
    // The same weights laid out by groups of 4 inputs, for the sparse product
    // (nnue/sparse_matvec.h), used by output() and value() when `sparse` is set:
    // same results, only the groups of h1 with a non-zero value are multiplied.
    alignas(64) int8_t h1_to_h2_sparse[H1_SIZE * H2_SIZE];
    bool sparse = false;
    alignas(64) int16_t h3_bias[H3_SIZE];
    alignas(64) int8_t h2_to_h3[H2_SIZE * H3_SIZE];
    alignas(64) int16_t output_bias[OUTPUT_SIZE + 1]{};
    alignas(64) int8_t h3_to_output[H3_SIZE * OUTPUT_SIZE];
    // Value networks (1 output): the value head is kept in FLOAT. It is not
    // clamped during training (weights up to ~13), so it does not fit the
    // int8 scale-64 format of the other layers; being 32 multiplications, it
    // costs nothing. value = tanh(Σ value_weight[i]·h3[i]/64 + value_bias),
    // for the side to move.
    int nb_outputs = OUTPUT_SIZE;
    alignas(64) float value_weight[H3_SIZE]{};
    float value_bias = 0;
    struct Accumulator {
        int16_t* acc;
        Accumulator() {
            acc = (int16_t*)yolah_aligned_alloc(64, 2 * H1_SIZE);
            memset(acc, 0, 2 * H1_SIZE);
        }
        ~Accumulator() {
            yolah_aligned_free(acc);
        }
        // Owns its buffer: movable, not copyable (a copy would free it twice).
        Accumulator(const Accumulator&) = delete;
        Accumulator& operator=(const Accumulator&) = delete;
        Accumulator(Accumulator&& o) noexcept : acc(o.acc) { o.acc = nullptr; }
        Accumulator& operator=(Accumulator&& o) noexcept { std::swap(acc, o.acc); return *this; }
    };
    NNUE_Quantized() = default;
    NNUE_Quantized(const std::string& nnue_parameters_filename) {
        load(nnue_parameters_filename);
    }
    void load(const std::string& filename);
    Accumulator make_accumulator() const;
    void init(const Yolah& yolah, Accumulator& a) { init(yolah, a.acc); }
    void play(uint8_t player, const Move& m, Accumulator& a) { play(player, m, a.acc); }
    void undo(uint8_t player, const Move& m, Accumulator& a) { undo(player, m, a.acc); }
    std::tuple<float, float, float> output(Accumulator& a) { return output(a.acc); }
    // Value in [-1, 1] for the side to move, for both kinds of network (see NNUE::value).
    float value(Accumulator& a, uint8_t side_to_move) { return value(a.acc, side_to_move); }
    // The same on a bare accumulator (H1_SIZE int16), for players that own their storage.
    void init(const Yolah& yolah, int16_t* acc);
    void play(uint8_t player, const Move& m, int16_t* acc);
    void undo(uint8_t player, const Move& m, int16_t* acc);
    std::tuple<float, float, float> output(const int16_t* acc);
    float value(const int16_t* acc, uint8_t side_to_move);
};

#endif
