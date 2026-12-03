// final_baby_check — doc/final_baby.cpp is the same code as player/normal_play_solver.cpp and
// test/sixsix_solve_main.cpp.
//
//   • the solver: on random positions (Baby Yolah at 12–18 free squares, and the 8×8 board
//     at 14–18), the same value AND the same node count as NormalPlaySolver (the same
//     search, move for move); a position and its images by the start's symmetries, the same
//     value;
//   • the tree: 36 Black moves, 1212 leaves, 304 tasks; every leaf is an image of its task
//     by one of the 4 symmetries, and no two tasks are images of each other;
//   • the combination: with every task known, the start's value is the minimax of the tree
//     computed directly; with some unknown, a value it gives as known never changes
//     however the unknown tasks are filled.
// Built and run by test/final_baby_check.sh.
#include "final_baby.h"
#include "normal_play_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
std::mt19937_64 rng(20261203);

// A random game from y until `free` free squares are left; false if someone had to pass
// (the solvers want positions before any pass).
bool play_to(Yolah& y, int free) {
    while (std::popcount(y.free_squares()) > free) {
        Yolah::MoveList ml;
        y.moves(ml);
        if (ml.size() == 1 && ml[0] == Move::none()) return false;
        y.play(ml[rng() % ml.size()]);
    }
    Yolah::MoveList ml;
    y.moves(ml);
    return !(ml.size() == 1 && ml[0] == Move::none());
}

uint64_t half_turn(uint64_t b) { uint64_t r = 0; for (; b; b &= b - 1) r |= uint64_t(1) << (63 - std::countr_zero(b)); return r; }
uint64_t diagonal(uint64_t b) { uint64_t r = 0; for (; b; b &= b - 1) { const int s = std::countr_zero(b); r |= uint64_t(1) << ((s % 8) * 8 + s / 8); } return r; }
uint64_t sym(uint64_t b, int k) { return k == 0 ? b : k == 1 ? half_turn(b) : k == 2 ? diagonal(b) : half_turn(diagonal(b)); }
Yolah image(const Yolah& y, int k) {
    Yolah r;
    r.set_state(sym(y.bitboard(Yolah::BLACK), k), sym(y.bitboard(Yolah::WHITE), k), sym(y.empty_bitboard(), k), 0, 0,
                uint16_t(y.current_player()));
    return r;
}
bool same(const Yolah& a, const Yolah& b) {
    return a.bitboard(Yolah::BLACK) == b.bitboard(Yolah::BLACK) && a.bitboard(Yolah::WHITE) == b.bitboard(Yolah::WHITE) &&
           a.empty_bitboard() == b.empty_bitboard();
}
}   // namespace

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    const int per_size = argc > 1 ? std::atoi(argv[1]) : 20;
    int fails = 0;

    // ── the solver ──
    long long positions = 0, bad_value = 0, bad_nodes = 0, bad_sym = 0, values[3] = {0, 0, 0};
    for (int board = 0; board < 2; board++)
        for (int free = (board == 0 ? 12 : 14); free <= 18; free += 2)
            for (int p = 0; p < per_size; p++) {
                Yolah y = board == 0 ? final_baby::start_position() : Yolah();
                if (!play_to(y, free)) { p--; continue; }
                NormalPlaySolver::Options o;
                o.tt_bits = 20;
                NormalPlaySolver real(o);
                final_baby::Solver doc(20);
                const int vr = real.solve(y), vd = doc.solve(y);
                positions++;
                values[vd + 1]++;
                if (vr != vd) bad_value++;
                if (real.nodes != doc.nodes) bad_nodes++;
                if (board == 0)
                    for (int k = 1; k < 4; k++) {
                        final_baby::Solver s(20);
                        if (s.solve(image(y, k)) != vd) bad_sym++;
                    }
            }
    std::printf("solver: %lld positions (values -1 %lld, 0 %lld, +1 %lld): %lld different values, %lld different node counts, %lld symmetric images with another value\n",
                positions, values[0], values[1], values[2], bad_value, bad_nodes, bad_sym);
    fails += bad_value + bad_nodes + bad_sym > 0;

    // ── the tree ──
    const final_baby::Tree t = final_baby::build_tree();
    size_t leaves = 0, bad_leaf = 0, twin_tasks = 0;
    for (size_t b = 0; b < t.black.size(); b++)
        for (size_t r = 0; r < t.white[b].size(); r++) {
            leaves++;
            Yolah y = final_baby::start_position();
            y.play(t.black[b]);
            y.play(t.white[b][r]);
            const Yolah& task = t.tasks[t.task[b][r]];
            bool ok = false;
            for (int k = 0; k < 4; k++) ok |= same(image(y, k), task);
            bad_leaf += !ok;
        }
    for (size_t i = 0; i < t.tasks.size(); i++)
        for (size_t j = i + 1; j < t.tasks.size(); j++)
            for (int k = 1; k < 4; k++) twin_tasks += same(image(t.tasks[i], k), t.tasks[j]);
    std::printf("tree: %zu Black moves, %zu leaves, %zu tasks (%d free squares each); %zu leaves not an image of their task, %zu pairs of tasks images of each other\n",
                t.black.size(), leaves, t.tasks.size(), std::popcount(t.tasks[0].free_squares()), bad_leaf, twin_tasks);
    fails += t.black.size() != 36 || leaves != 1212 || t.tasks.size() != 304 || bad_leaf || twin_tasks;

    // ── the combination ──
    int bad_full = 0, bad_partial = 0, known_partial = 0;
    for (int trial = 0; trial < 2000; trial++) {
        std::vector<int> v(t.tasks.size());
        for (int& x : v) x = int(rng() % 3) - 1;
        if (trial % 3 == 0) for (int& x : v) x = (rng() % 10) ? 1 : x;   // mostly Black wins after White's reply: a lost start
        // direct minimax: Black maximises over its moves the minimum over White's replies
        int start = -1;
        for (size_t b = 0; b < t.black.size(); b++) {
            int m = 1;
            for (int i : t.task[b]) m = std::min(m, v[i]);
            start = std::max(start, m);
        }
        bad_full += final_baby::combine(t, v).start != start;
        // some tasks unknown: a known start must equal the full one
        std::vector<int> part = v;
        for (int& x : part) if (rng() % 2) x = 2;
        const int ps = final_baby::combine(t, part).start;
        if (ps != 2) { known_partial++; bad_partial += ps != start; }
    }
    std::printf("combine: 2000 trials: %d wrong with every task known; %d starts known early, %d of them wrong\n", bad_full, known_partial, bad_partial);
    fails += bad_full + bad_partial > 0;

    std::printf(fails ? "FAILED\n" : "OK: doc/final_baby.cpp gives the same results\n");
    return fails ? 1 : 0;
}
