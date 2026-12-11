// lone_check.cpp — the "all targets" goal with one side blocked for good: the path search
// (EndgameSolverOptions::lone, EndgameSolver::lone_wins) against the minimax without it, on
// random positions (targets owned or not, ordered or not, either side to move). With "both",
// the other side moves too (EndgameSolverOptions::lone_nodes: a side that cannot win alone
// cannot win), against the minimax without lone_wins at all.
//   g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc test/lone_check.cpp app/build/libyolah_engine.a -fopenmp -o app/build/lone_check
//   ./app/build/lone_check [positions] [both]
#include "endgame_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    const int nb = argc > 1 ? std::atoi(argv[1]) : 2000;
    const bool both = argc > 2 && std::string(argv[2]) == "both";
    std::mt19937_64 rng(12345);
    int done = 0, diff = 0, wins = 0;
    while (done < nb) {
        // a small free area: 9 to 18 free squares, the rest holes
        const int nfree = 9 + int(rng() % 10);
        uint64_t freeb = 0;
        int sq = int(rng() % 64);
        freeb |= uint64_t(1) << sq;
        while (std::popcount(freeb) < nfree) {   // grow a connected-ish blob
            const int s = int(rng() % 64);
            const uint64_t bit = uint64_t(1) << s;
            const uint64_t row = freeb | ((freeb << 1) & 0xfefefefefefefefeULL) | ((freeb >> 1) & 0x7f7f7f7f7f7f7f7fULL);
            if ((row | (row << 8) | (row >> 8)) & bit) freeb |= bit;
        }
        // the lone side's moving pieces: 1 or 2 on free squares
        const int lone = int(rng() % 2);
        uint64_t mine = 0, theirs = 0;
        const int nm = 1 + int(rng() % 2);
        while (std::popcount(mine) < nm) { const int s = int(rng() % 64); if (freeb >> s & 1) mine |= uint64_t(1) << s; }
        if (both) {   // the other side's moving pieces: 1 or 2 more
            const int nt = 1 + int(rng() % 2);
            while (std::popcount(theirs) < nt) { const int s = int(rng() % 64); if ((freeb & ~mine) >> s & 1) theirs |= uint64_t(1) << s; }
        }
        uint64_t freeleft = freeb & ~mine & ~theirs;
        const uint64_t g = freeleft | ((freeleft << 1) & 0xfefefefefefefefeULL) | ((freeleft >> 1) & 0x7f7f7f7f7f7f7f7fULL);
        const uint64_t near = g | (g << 8) | (g >> 8);
        // (the game has 4 pieces a side: the others stand away from the free squares, blocked)
        for (int k = 0; k < 400 && std::popcount(theirs) < 4; k++) { const int s = int(rng() % 64); if (!(near >> s & 1) && !(freeb >> s & 1)) theirs |= uint64_t(1) << s; }
        for (int k = 0; k < 400 && std::popcount(mine) < 4; k++) { const int s = int(rng() % 64); if (!(near >> s & 1) && !(freeb >> s & 1) && !(theirs >> s & 1)) mine |= uint64_t(1) << s; }
        if (std::popcount(theirs) < 4 || std::popcount(mine) < 4) continue;
        // targets: 2 to 5 among the free squares, owners and orders at random
        EndgameSolverOptions o;
        o.goal = EndgameGoal::All;
        o.tt_bits = 16;
        const int nt = 2 + int(rng() % 4);
        uint64_t t = 0;
        while (std::popcount(t) < nt) { const int s = int(rng() % 64); if (freeleft >> s & 1) t |= uint64_t(1) << s; }
        o.targets = t;
        for (uint64_t b = t; b; b &= b - 1) {
            const int s = __builtin_ctzll(b);
            const int r = int(rng() % 4);
            if (r == 1) o.only[size_t(lone)] |= uint64_t(1) << s;
            if (r == 2) o.only[size_t(1 - lone)] |= uint64_t(1) << s;
            if (rng() % 2) o.order[size_t(s)] = uint8_t(1 + rng() % 3);
        }
        const uint64_t holes = ~(freeb | theirs) & ~mine;
        const int stm = int(rng() % 2);
        Yolah y;
        y.set_state(lone == Yolah::BLACK ? mine : theirs, lone == Yolah::BLACK ? theirs : mine, holes, 0, 0, uint16_t(stm));
        EndgameSolver a(o);
        o.lone = false;
        o.lone_nodes = 0;
        EndgameSolver b(o);
        const auto ra = a.solve(y, true), rb = b.solve(y, true);
        done++;
        wins += ra.value != 0;
        if ((ra.value > 0) != (rb.value > 0) || (ra.value < 0) != (rb.value < 0)) {
            if (++diff <= 5) std::printf("mismatch: lone %d, minimax %d\n", ra.value, rb.value);
        }
    }
    std::printf("%d positions (%d won by someone): %d different\n", done, wins, diff);
    return diff != 0;
}
