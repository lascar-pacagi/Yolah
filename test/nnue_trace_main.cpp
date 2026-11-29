// nnue_trace_main.cpp — the dev player's NNUE on one position, every layer written
// out as JSON (for the "_reel" picture of doc/build_net_visuals.py).
//
//   g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Innue -Idoc test/nnue_trace_main.cpp \
//       doc/final_nnue.cpp app/build/libyolah_engine.a -fopenmp -o app/build/nnue_trace
//   app/build/nnue_trace WEIGHTS BLACK WHITE HOLES > doc/figs/nnue_trace.json
//
// BLACK, WHITE, HOLES: the bitboards (decimal); the side to move follows the number
// of holes (no pass before). The layers are those of final_nnue::Network::value
// (doc/final_nnue.cpp), computed here the same way and checked against it.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "game.h"               // every header final_nnue.h includes, BEFORE the define below
#include "move.h"
#include "magic.h"
#include "zobrist.h"
#define private public          // read the network's weights (a tracing tool, not engine code)
#include "final_nnue.h"
#undef private

using namespace final_nnue;

template <class T>
static void list(const char* name, const T* v, int n, bool last = false) {
    std::printf("\"%s\": [", name);
    for (int i = 0; i < n; i++) std::printf("%s%d", i ? ", " : "", int(v[i]));
    std::printf("]%s\n", last ? "" : ",");
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: nnue_trace WEIGHTS BLACK WHITE HOLES\n");
        return 1;
    }
    magic::init();
    zobrist::init();
    const Network net(argv[1]);
    const uint64_t black = std::stoull(argv[2]), white = std::stoull(argv[3]), holes = std::stoull(argv[4]);
    const int nh = std::popcount(holes);
    Yolah y;
    y.set_state(black, white, holes, uint16_t((nh + 1) / 2), uint16_t(nh / 2), uint16_t(nh));
    Accumulator acc;
    net.init(y, acc);
    const int stm = y.current_player();
    const int b = net.head_of(holes), set = net.set_of(holes);
    // the inputs of each view: its rows of the 192 (mine, his, holes)
    int in[2][INPUTS] = {};
    for (int view = 0; view < 2; view++)
        for (int sq = 0; sq < 64; sq++) {
            const uint64_t bit = uint64_t(1) << sq;
            const uint64_t mine = view == Yolah::BLACK ? black : white, his = view == Yolah::BLACK ? white : black;
            const int r = Network::row(view, sq);
            if (mine & bit) in[view][r] = 1;
            if (his & bit) in[view][64 + r] = 1;
            if (holes & bit) in[view][128 + r] = 1;
        }
    int8_t h1[FC2_IN];
    for (int i = 0; i < H1; i++) h1[i] = int8_t(std::clamp<int>(acc.view[stm][i], 0, SCALE));
    for (int i = 0; i < H1; i++) h1[H1 + i] = int8_t(std::clamp<int>(acc.view[1 - stm][i], 0, SCALE));
    net.space_inputs(y, h1 + 2 * H1);
    int8_t h2[H2], h3[H3];
    const int8_t* w2 = net.fc2.data() + size_t(b) * H2 * FC2_IN;
    for (int o = 0; o < H2; o++) {
        int32_t s = 0;
        for (int i = 0; i < FC2_IN; i++) s += int32_t(w2[size_t(o) * FC2_IN + i]) * h1[i];
        h2[o] = int8_t(std::clamp((s + net.fc2_bias[b * H2 + o]) >> SHIFT, 0, SCALE));
    }
    const int8_t* w3 = net.fc3.data() + size_t(b) * H3 * H2;
    for (int o = 0; o < H3; o++) {
        int32_t s = 0;
        for (int i = 0; i < H2; i++) s += int32_t(w3[o * H2 + i]) * h2[i];
        h3[o] = int8_t(std::clamp((s + net.fc3_bias[b * H3 + o]) >> SHIFT, 0, SCALE));
    }
    float s = 0;
    for (int i = 0; i < H3; i++) s += net.fc4[b * H3 + i] * h3[i];
    const float v = std::tanh(s / SCALE + net.fc4_bias[b]);
    const float check = net.value(acc, y);
    if (std::fabs(v - check) > 1e-6f) {
        std::fprintf(stderr, "trace %f != value %f\n", v, check);
        return 1;
    }
    std::printf("{\n\"stm\": %d, \"holes\": %d, \"set\": %d, \"head\": %d, \"value\": %.6f,\n", stm, nh, set, b, v);
    list("in_us", in[stm], INPUTS);
    list("in_them", in[1 - stm], INPUTS);
    list("acc_us", acc.view[stm], H1);
    list("acc_them", acc.view[1 - stm], H1);
    list("space", h1 + 2 * H1, SPACE);
    list("h2", h2, H2);
    list("h3", h3, H3, true);
    std::printf("}\n");
}
