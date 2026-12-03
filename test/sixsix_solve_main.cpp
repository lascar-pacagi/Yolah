// sixsix_solve_main.cpp — solving Baby Yolah, Yolah on the 6×6 board (the user's idea and
// name, 2026-12-03): the 8×8 board with a ring of holes around b2-g7 and the start reproduced
// inside it, Black b2 g7 e4 d5, White b7 g2 d4 e5, Black to move: 28 free squares instead of
// 56. The result is win,
// draw or loss (player/normal_play_solver.h: who is blocked first decides).
//
// The work is split on the cluster by the positions two plies deep (Black's move, White's
// reply). The start keeps the four symmetries that keep the 8×8 start (identity, half turn,
// both diagonal reflections), and so do the results: only one position per class of
// symmetric positions is solved (a task), the others take its value.
//
//   ./sixsix_solve --list                         the tasks: their number, then one line each
//   ./sixsix_solve --task I [--tt BITS] [--out F] [--progress S]
//                                                 solve task I (Black to move); appends
//                                                 "I value nodes seconds" to F (or stdout);
//                                                 every S seconds (1800) a line "progress: …
//                                                 nodes" on stdout (the log)
//   ./sixsix_solve --combine F...                 the results back up the tree (minimax): each
//                                                 Black first move's value, and the start's
//
// Values are for the side to move: +1 win, 0 draw, −1 loss. A local measure (2026-12-03,
// positions k plies in): median nodes 6 M at 20 free squares, about 230 M at 22, ×6 per free
// square → about 10^10 nodes per task (26 free squares), an hour or so on one thread.
#include "normal_play_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <bit>
#include <tuple>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
uint64_t sq(const char* s) { return uint64_t(1) << ((s[1] - '1') * 8 + (s[0] - 'a')); }

Yolah start_position() {
    uint64_t ring = 0;
    for (int i = 0; i < 64; i++) {
        const int f = i % 8, r = i / 8;
        if (f == 0 || f == 7 || r == 0 || r == 7) ring |= uint64_t(1) << i;
    }
    Yolah y;
    y.set_state(sq("b2") | sq("g7") | sq("e4") | sq("d5"), sq("b7") | sq("g2") | sq("d4") | sq("e5"), ring, 0, 0, 0);
    return y;
}

// The four symmetries that keep the start, on a bitboard (a1 = bit 0).
uint64_t rot180(uint64_t b) {
    uint64_t r = 0;
    for (; b; b &= b - 1) r |= uint64_t(1) << (63 - std::countr_zero(b));
    return r;
}
uint64_t diag(uint64_t b) {        // the a1-h8 reflection: (file, rank) → (rank, file)
    uint64_t r = 0;
    for (; b; b &= b - 1) { const int s = std::countr_zero(b); r |= uint64_t(1) << ((s % 8) * 8 + s / 8); }
    return r;
}
uint64_t sym(uint64_t b, int k) { return k == 0 ? b : k == 1 ? rot180(b) : k == 2 ? diag(b) : rot180(diag(b)); }

// A class of symmetric positions: the smallest (black, white, holes) of the four images.
struct Key {
    uint64_t b, w, h;
    bool operator<(const Key& o) const { return std::tie(b, w, h) < std::tie(o.b, o.w, o.h); }
};
Key canonical(const Yolah& y) {
    Key best{~0ull, ~0ull, ~0ull};
    for (int k = 0; k < 4; k++) {
        const Key c{sym(y.bitboard(Yolah::BLACK), k), sym(y.bitboard(Yolah::WHITE), k), sym(y.empty_bitboard(), k)};
        if (c < best) best = c;
    }
    return best;
}

std::string name(int s) { return {char('a' + s % 8), char('1' + s / 8)}; }

// The tree two plies deep: Black's moves, White's replies, the task of each leaf.
struct Tree {
    std::vector<Move> black;                       // Black's moves from the start
    std::vector<std::vector<Move>> white;          // White's replies after each
    std::vector<std::vector<int>> task;            // the task of each (move, reply); −1: White passes (none here)
    std::vector<Yolah> tasks;                      // one position per class, Black to move
};
Tree build_tree() {
    Tree t;
    const Yolah s = start_position();
    Yolah::MoveList bl;
    s.moves(bl);
    std::map<Key, int> index;
    for (const Move bm : bl) {
        t.black.push_back(bm);
        Yolah a = s;
        a.play(bm);
        Yolah::MoveList wl;
        a.moves(wl);
        t.white.emplace_back(wl.begin(), wl.end());
        t.task.emplace_back();
        for (const Move wm : wl) {
            Yolah b = a;
            b.play(wm);
            const Key k = canonical(b);
            auto it = index.find(k);
            if (it == index.end()) {
                it = index.emplace(k, int(t.tasks.size())).first;
                t.tasks.push_back(b);
            }
            t.task.back().push_back(it->second);
        }
    }
    return t;
}
}   // namespace

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    const Tree tree = build_tree();
    std::string mode = argc > 1 ? argv[1] : "--list";
    if (mode == "--list") {
        size_t leaves = 0;
        for (auto& w : tree.white) leaves += w.size();
        std::printf("Baby Yolah: %zu tasks (%zu Black moves, %zu positions two plies deep, %d free squares each)\n", tree.tasks.size(),
                    tree.black.size(), leaves, std::popcount(tree.tasks[0].free_squares()));
        for (size_t i = 0; i < tree.tasks.size(); i++) {
            Yolah::MoveList l;
            tree.tasks[i].moves(l);
            std::printf("task %3zu: %zu Black moves\n", i, l.size());
        }
        return 0;
    }
    if (mode == "--task") {
        const int i = std::atoi(argv[2]);
        int tt = 27, progress = 1800;
        std::string out;
        for (int a = 3; a + 1 < argc; a += 2) {
            if (!std::strcmp(argv[a], "--tt")) tt = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--out")) out = argv[a + 1];
            else if (!std::strcmp(argv[a], "--progress")) progress = std::atoi(argv[a + 1]);
        }
        if (i < 0 || i >= int(tree.tasks.size())) { std::fprintf(stderr, "task %d out of range (0..%zu)\n", i, tree.tasks.size() - 1); return 1; }
        NormalPlaySolver::Options o;
        o.tt_bits = tt;
        NormalPlaySolver solver(o);
        const auto t0 = std::chrono::steady_clock::now();
        // The progress, from a watcher thread: the solver's node count, read without a lock
        // (a 64-bit counter on x86: the value read is at worst a little late), never written.
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::thread watcher([&] {
            std::unique_lock lk(mu);
            while (!cv.wait_for(lk, std::chrono::seconds(std::max(1, progress)), [&] { return done; })) {
                const uint64_t n = *reinterpret_cast<volatile const uint64_t*>(&solver.nodes);
                const double h = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 3600;
                std::printf("progress: task %d, %.1f h, %.3g nodes, %.3g nodes/s\n", i, h, double(n), n / (h * 3600));
                std::fflush(stdout);
            }
        });
        const int v = solver.solve(tree.tasks[i]);
        { std::lock_guard lk(mu); done = true; }
        cv.notify_all();
        watcher.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char line[128];
        std::snprintf(line, sizeof line, "%d %d %llu %.1f\n", i, v, (unsigned long long)solver.nodes, sec);
        if (out.empty()) std::fputs(line, stdout);
        else std::ofstream(out, std::ios::app) << line;
        return 0;
    }
    if (mode == "--combine") {
        std::map<int, int> val;                     // task → value for Black to move
        for (int a = 2; a < argc; a++) {
            std::ifstream f(argv[a]);
            for (std::string l; std::getline(f, l);) {
                std::istringstream ss(l);
                int i, v;
                if (ss >> i >> v) val[i] = v;
            }
        }
        // White's value after each Black move: the best of its replies, −(Black's value there);
        // known when a reply wins for White, or when every reply is known.
        int best = -2, unknown_moves = 0;
        for (size_t b = 0; b < tree.black.size(); b++) {
            int w = -2, missing = 0;
            for (int t : tree.task[b]) {
                auto it = val.find(t);
                if (it == val.end()) { missing++; continue; }
                w = std::max(w, -it->second);
            }
            const bool known = w == 1 || missing == 0;
            const Move m = tree.black[b];
            std::printf("%s-%s: %s (%zu replies, %d not solved yet)\n", name(m.from_sq()).c_str(), name(m.to_sq()).c_str(),
                        known ? (w == 1 ? "loss for Black" : w == 0 ? "draw" : "win for Black") : "unknown", tree.task[b].size(), missing);
            if (known) best = std::max(best, -w);
            else unknown_moves++;
        }
        std::printf("%zu of %zu tasks solved; the start: ", val.size(), tree.tasks.size());
        if (best == 1) std::printf("WIN for Black (a winning first move is known)\n");
        else if (unknown_moves == 0) std::printf("%s\n", best == 0 ? "DRAW" : "LOSS for Black");
        else std::printf("not known yet (best known so far for Black: %s)\n", best == 0 ? "draw" : best == -1 ? "loss" : "none");
        return 0;
    }
    std::fprintf(stderr, "usage: sixsix_solve --list | --task I [--tt BITS] [--out FILE] | --combine FILE...\n");
    return 1;
}
