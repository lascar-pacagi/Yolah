// nnue_phase_jump_main.cpp — how much does the dev NNUE's value jump when the phase
// changes (fc1 weight set: holes × 4 / 57; head of layers 2-4: holes × 8 / 57)?
//
//   g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Innue -Idoc test/nnue_phase_jump_main.cpp \
//       doc/final_nnue.cpp app/build/libyolah_engine.a -fopenmp -o app/build/nnue_phase_jump
//   app/build/nnue_phase_jump WEIGHTS [GAME_FILES=20]
//
// On the positions of real games (data/games), for a position with h holes on a phase
// boundary (its head or its set differs from that of h − 1 holes):
//   jump      = |v(phase of h) − v(phase of h − 1)|, both on the SAME position: what a
//               search sees when it compares leaves on both sides of the boundary
//   head only = only the head of h − 1 (same set); set only = only the set of h − 1
// and, as the scale, the change of the value along the game: |v(x) + v(next)| (each value
// is for its side to move, hence the +), for the moves that cross a boundary and the others.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "game.h"               // every header final_nnue.h includes, BEFORE the define below
#include "move.h"
#include "magic.h"
#include "zobrist.h"
#define private public          // the network's weights (a measuring tool, not engine code)
#include "final_nnue.h"
#undef private

using namespace final_nnue;

// The value of `y` with layer-1 weight set `set` and head `b` (as Network::value).
static float value_with(const Network& net, const Yolah& y, int set, int b) {
    const uint64_t pieces[2] = { y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE) };
    const uint64_t holes = y.empty_bitboard();
    const int8_t* w1 = net.fc1.data() + size_t(set) * INPUTS * H1;
    const int16_t* b1 = net.fc1_bias.data() + size_t(set) * H1;
    int16_t acc[2][H1];
    for (int v : { Yolah::BLACK, Yolah::WHITE }) {
        for (int j = 0; j < H1; j++) acc[v][j] = b1[j];
        auto add = [&](uint64_t bb, int plane) {
            for (; bb; bb &= bb - 1) {
                const int8_t* w = w1 + size_t(plane + Network::row(v, std::countr_zero(bb))) * H1;
                for (int j = 0; j < H1; j++) acc[v][j] = int16_t(acc[v][j] + w[j]);
            }
        };
        add(pieces[v], 0);
        add(pieces[1 - v], 64);
        add(holes, 128);
    }
    const int stm = y.current_player();
    int8_t h1[FC2_IN];
    for (int i = 0; i < H1; i++) h1[i] = int8_t(std::clamp<int>(acc[stm][i], 0, SCALE));
    for (int i = 0; i < H1; i++) h1[H1 + i] = int8_t(std::clamp<int>(acc[1 - stm][i], 0, SCALE));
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
    return std::tanh(s / SCALE + net.fc4_bias[b]);
}

struct Stat {
    std::vector<float> d;
    void add(float x) { d.push_back(std::fabs(x)); }
    double mean() const { double s = 0; for (float x : d) s += x; return d.empty() ? 0 : s / d.size(); }
    double q(double p) {
        if (d.empty()) return 0;
        std::sort(d.begin(), d.end());
        return d[std::min(d.size() - 1, size_t(p * d.size()))];
    }
    std::string text() {
        char b[96];
        std::snprintf(b, sizeof b, "%8zu  %.4f  %.4f  %.4f", d.size(), mean(), q(0.5), q(0.9));
        return b;
    }
};

int main(int argc, char* argv[]) {
    if (argc < 2) { std::fprintf(stderr, "usage: nnue_phase_jump WEIGHTS [GAME_FILES]\n"); return 1; }
    magic::init();
    zobrist::init();
    const Network net(argv[1]);
    const int max_files = argc > 2 ? std::atoi(argv[2]) : 20;
    std::vector<std::filesystem::path> files;
    for (auto& e : std::filesystem::directory_iterator("data/games")) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    if (int(files.size()) > max_files) files.resize(max_files);

    Stat jump[MAX_HOLES + 1], head_only[MAX_HOLES + 1], set_only[MAX_HOLES + 1];
    Stat step_cross, step_plain;
    long long same_sign[MAX_HOLES + 1] = {}, flipped[MAX_HOLES + 1] = {};   // v and v(phase h − 1): same sign / v0 ≈ −v
    long long positions = 0, checked = 0;
    for (auto& path : files) {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> e((std::istreambuf_iterator<char>(f)), {});
        size_t n = 0;
        while (n + 1 < e.size()) {
            const int nb = e[n];
            const uint8_t* mv = &e[n + 2];
            Yolah y;
            float prev_v = 0;
            int prev_h = -1;
            for (int i = 0; i <= nb && !y.game_over(); i++) {
                const uint64_t holes = y.empty_bitboard();
                const int h = std::popcount(holes);
                const int set = net.set_of(holes), b = net.head_of(holes);
                const float v = value_with(net, y, set, b);
                if (checked < 200) {      // the copy above = Network::value
                    Accumulator acc;
                    net.init(y, acc);
                    if (std::fabs(net.value(acc, y) - v) > 1e-6f) { std::fprintf(stderr, "mismatch\n"); return 1; }
                    checked++;
                }
                positions++;
                if (h > 0) {
                    const uint64_t fewer = holes & (holes - 1);       // h − 1 holes (for set_of / head_of)
                    const int set0 = net.set_of(fewer), b0 = net.head_of(fewer);
                    if (b0 != b || set0 != set) {
                        const float v0 = value_with(net, y, set0, b0);
                        jump[h].add(v - v0);
                        same_sign[h] += (v > 0) == (v0 > 0);
                        flipped[h] += std::fabs(v + v0) < 0.1f;
                        if (b0 != b) head_only[h].add(v - value_with(net, y, set, b0));
                        if (set0 != set) set_only[h].add(v - value_with(net, y, set0, b));
                    }
                }
                if (prev_h >= 0 && h == prev_h + 1) {                 // the previous ply was a move (not a pass)
                    const uint64_t ph = holes & (holes - 1);
                    const bool cross = net.head_of(ph) != b || net.set_of(ph) != set;
                    (cross ? step_cross : step_plain).add(prev_v + v);
                }
                prev_v = v;
                prev_h = h;
                if (i == nb) break;
                Move m(Square(mv[2 * i]), Square(mv[2 * i + 1]));
                if (mv[2 * i] == mv[2 * i + 1]) m = Move::none();
                y.play(m);
            }
            n += 2 + 2 * nb + 2;
        }
    }
    std::printf("%lld positions (%zu game files); values in [-1, 1] for the side to move\n\n", positions, files.size());
    std::printf("holes  what changes        |    n      mean    median  p90   of |v(phase h) - v(phase h-1)|   same sign   |v + v0| < 0.1\n");
    for (int h = 1; h <= MAX_HOLES; h++) {
        if (jump[h].d.empty()) continue;
        const bool both = !set_only[h].d.empty();
        std::printf("%5d  %-20s| %s   %5.1f %%      %5.1f %%\n", h, both ? "set + head" : "head", jump[h].text().c_str(),
                    100.0 * same_sign[h] / jump[h].d.size(), 100.0 * flipped[h] / jump[h].d.size());
        if (both) {
            std::printf("%5s  %-20s| %s\n", "", "  head only", head_only[h].text().c_str());
            std::printf("%5s  %-20s| %s\n", "", "  set only", set_only[h].text().c_str());
        }
    }
    std::printf("\nthe scale: |v(x) + v(next)| along the games      n      mean    median  p90\n");
    std::printf("  moves inside a phase                     %s\n", step_plain.text().c_str());
    std::printf("  moves that cross a boundary              %s\n", step_cross.text().c_str());
}
