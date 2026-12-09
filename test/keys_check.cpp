// keys_check — checks the exact solver's goal Keys (player/endgame_solver.h, game/key_rules.h)
// against a plain minimax that follows the rule word for word, on random positions: random
// holes and pieces, 1 to 3 key pieces spread over the sides, with or without a limit.
//
//   keys_check [positions] [max free squares]
//
// Built against the app's engine library:
//   g++ -std=gnu++23 -O2 -march=native -mavx2 -ffast-math -fopenmp -D_GLIBCXX_USE_CXX11_ABI=1 -Igame -Iplayer -Imisc \
//       test/keys_check.cpp app/build/libyolah_engine.a -o app/build/keys_check
#include "endgame_solver.h"
#include "key_rules.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

// The value for the side to move: +1 it wins, −1 it loses, 0 a draw (the limit, both held;
// or the game over with no key piece blocked: only possible without any).
static int reference(Yolah& y, const KeyState& k, uint64_t& nodes) {
    ++nodes;
    if (y.game_over()) return 0;
    Yolah::MoveList moves;
    y.moves(moves);
    const int us = y.current_player();
    int best = -2;
    for (Move m : moves) {
        const KeyState a = k.after(us, m);
        y.play(m);
        int v = a.verdict(y, us);
        if (!v) v = a.left == 0 ? a.at_limit(us) : -reference(y, a, nodes);
        y.undo(m);
        best = std::max(best, v);
        if (best == 1) break;
    }
    return best;
}

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    const int n = argc > 1 ? std::atoi(argv[1]) : 300;
    const int max_free = argc > 2 ? std::atoi(argv[2]) : 14;
    std::mt19937_64 rng(12345);
    EndgameSolver::Options opt;
    opt.goal = EndgameGoal::Keys;
    opt.pass_rule = false;
    opt.tt_bits = 18;
    EndgameSolver solver(opt);
    opt.threads = 4;
    opt.split_min_free = 6;
    EndgameSolver parallel(opt);
    int bad = 0, done = 0, wins = 0, draws = 0, losses = 0;
    uint64_t ref_nodes = 0, sol_nodes = 0;
    for (int t = 0; t < n; t++) {
        // 8 pieces on random squares, a random number of free squares, the rest holes
        int sq[64];
        for (int i = 0; i < 64; i++) sq[i] = i;
        std::shuffle(sq, sq + 64, rng);
        const int nfree = 6 + int(rng() % (max_free - 5));
        uint64_t b = 0, w = 0, e = 0;
        for (int i = 0; i < 4; i++) b |= uint64_t(1) << sq[i];
        for (int i = 4; i < 8; i++) w |= uint64_t(1) << sq[i];
        for (int i = 8 + nfree; i < 64; i++) e |= uint64_t(1) << sq[i];
        Yolah y;
        y.set_state(b, w, e, 0, 0, int(rng() % 2));
        KeyState k;
        const int nk = 1 + int(rng() % 3);
        for (int i = 0; i < nk; i++) {
            const int p = int(rng() % 8);
            k.pieces[p < 4 ? 0 : 1] |= uint64_t(1) << sq[p];
        }
        k.left = rng() % 3 == 0 ? -1 : 1 + int(rng() % 9);
        // a puzzle never starts with a key piece blocked, nor with one side's keys and no limit
        if (KeyState::any_blocked(k.pieces[0] | k.pieces[1], y.free_squares()) || y.game_over()) { t--; continue; }
        if (k.left < 0 && (!k.pieces[0] || !k.pieces[1])) k.left = 1 + int(rng() % 9);
        Yolah c = y;
        const int ref = reference(c, k, ref_nodes);
        solver.clear();
        const EndgameSolver::Result r = solver.solve(y, false, nullptr, nullptr, 0, &k);
        const EndgameSolver::Result rw = solver.solve(y, true, nullptr, nullptr, 0, &k);   // the same table: its bounds reused
        parallel.clear();
        const EndgameSolver::Result rp = parallel.solve(y, false, nullptr, nullptr, 0, &k);
        sol_nodes += r.nodes;
        done++;
        wins += ref > 0, draws += ref == 0, losses += ref < 0;
        // the solver's move must keep the value
        int mv = 2;
        {
            const KeyState a = k.after(y.current_player(), r.move);
            Yolah d = y;
            d.play(r.move);
            mv = a.verdict(d, y.current_player());
            if (!mv) {
                uint64_t nn = 0;
                mv = a.left == 0 ? a.at_limit(y.current_player()) : -reference(d, a, nn);
            }
        }
        if (r.value != ref || rw.value != ref || rp.value != ref || mv != ref) {
            bad++;
            if (bad <= 5) std::printf("position %d: reference %d, solver %d, wld %d, 4 threads %d, its move %d (left %d)\n", t, ref, r.value, rw.value, rp.value, mv, k.left);
        }
    }
    std::printf("%d positions (%d won, %d drawn, %d lost for the side to move): %d different; nodes: reference %llu, solver %llu\n",
                done, wins, draws, losses, bad, (unsigned long long)ref_nodes, (unsigned long long)sol_nodes);
    return bad ? 1 : 0;
}
