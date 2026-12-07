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
//                 [--strategy F] [--stop N]    then the strategy: the proof tree down to N
//                                                 free squares (16), written to F (Strategy below;
//                                                 default with --out: strategy_I.bin next to it)
//   ./sixsix_solve --check-strategy K SEED STOP   the strategy's check on a smaller position: K
//                                                 random plies from the start, solved, its strategy
//                                                 down to STOP free squares, then every record
//                                                 checked by a fresh solver, and the tree closed
//                                                 (every opponent move leads to a stored position
//                                                 or to the end of the walk)
//   ./sixsix_solve --combine F...                 the results back up the tree (minimax): each
//                                                 Black first move's value, and the start's
//   ./sixsix_solve --open F...                    the tasks not solved yet under the Black first
//                                                 moves that can still win (no White reply holds
//                                                 the draw yet), one line: the ones that decide
//                                                 whether Black wins (sixsix_solve.sh prioritize)
//
// Values are for the side to move: +1 win, 0 draw, −1 loss. A local measure (2026-12-03,
// positions k plies in): median nodes 6 M at 20 free squares, about 230 M at 22, ×6 per free
// square → about 10^10 nodes per task (26 free squares), an hour or so on one thread.
#include "normal_play_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <bit>
#include <set>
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
#include <random>
#include <unordered_set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ── The strategy (the weak solution is the value AND how to reach it) ─────────
// After the solve, while the table still holds the proof, the proof tree is walked down to
// `stop` free squares (16: below that, a solver finds the move live at once; at 20 free
// squares it may take up to a minute). The side whose strategy it is (S, aiming at least t: +1 a win, 0 a
// draw): at S's positions one move, checked by the solver (the table's move first, then
// the fewest replies first); at the opponent's, every move. A won task gives the winner's
// strategy, a drawn one both sides' (each holds the draw). Positions where a side is
// blocked are not stored: the result is then decided, whatever is played.
// The file: one record per S position, 27 bytes, little endian: Black's, White's and the
// holes' bitboards (3 × uint64, a1 = bit 0), the side to move (0 Black, 1 White), the
// move's from and to squares (uint8 each). The positions are the real ones of the task's
// tree (no symmetry applied: the task is the representative of its class).
struct Strategy {
    NormalPlaySolver& solver;
    int stop;
    std::ofstream& out;
    uint64_t records = 0, checks = 0;
    std::unordered_set<uint64_t> seen;   // positions already expanded (the tree has transpositions)
    std::string error;

    static uint64_t hash(const Yolah& y) {
        uint64_t h = y.bitboard(Yolah::BLACK) * 0x9e3779b97f4a7c15ULL;
        h = (h ^ (h >> 29) ^ y.bitboard(Yolah::WHITE)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 31) ^ y.empty_bitboard()) * 0x94d049bb133111ebULL;
        return h ^ (h >> 30) ^ uint64_t(y.current_player());
    }
    static bool blocked(const Yolah& y, int side) {
        Yolah::MoveList l;
        y.moves(uint8_t(side), l);
        return l.size() == 1 && l[0] == Move::none();
    }
    void write(const Yolah& y, Move m) {
        const uint64_t bb[3] = {y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard()};
        out.write(reinterpret_cast<const char*>(bb), sizeof bb);
        const uint8_t t[3] = {uint8_t(y.current_player()), uint8_t(m.from_sq()), uint8_t(m.to_sq())};
        out.write(reinterpret_cast<const char*>(t), 3);
        records++;
    }
    void walk(const Yolah& y, int side, int t) {
        if (!error.empty()) return;
        if (std::popcount(y.free_squares()) <= stop) return;
        if (blocked(y, Yolah::BLACK) || blocked(y, Yolah::WHITE)) return;
        if (!seen.insert(hash(y)).second) return;
        Yolah::MoveList l;
        y.moves(l);
        if (int(y.current_player()) == side) {
            // the candidates: the table's move, then the fewest replies first
            std::vector<std::pair<int, Move>> cand;
            const Move h = solver.hint(y);
            for (Move m : l) {
                Yolah c = y;
                c.play(m);
                const auto [b0, b1, b2, b3] = c.moves_bb(c.current_player());
                cand.push_back({m == h ? -1 : std::popcount(b0) + std::popcount(b1) + std::popcount(b2) + std::popcount(b3), m});
            }
            std::stable_sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first < b.first; });
            for (auto& [r, m] : cand) {
                Yolah c = y;
                c.play(m);
                checks++;
                if (!solver.at_least(c, 1 - t)) {   // the opponent gets at most −t: S at least t
                    write(y, m);
                    walk(c, side, t);
                    return;
                }
            }
            error = "no move keeps the value";   // a bug: the solve said S gets at least t here
        } else {
            for (Move m : l) {
                Yolah c = y;
                c.play(m);
                walk(c, side, t);
            }
        }
    }
};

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
        int tt = 27, progress = 1800, stop = 16;
        std::string out, strategy;
        for (int a = 3; a + 1 < argc; a += 2) {
            if (!std::strcmp(argv[a], "--tt")) tt = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--out")) out = argv[a + 1];
            else if (!std::strcmp(argv[a], "--progress")) progress = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--strategy")) strategy = argv[a + 1];
            else if (!std::strcmp(argv[a], "--stop")) stop = std::atoi(argv[a + 1]);
        }
        // The strategy by default next to the value (results/strategy_I.bin): the array tasks
        // already queued run the batch script of their submission, but build this program anew.
        if (strategy.empty() && !out.empty()) {
            const size_t slash = out.rfind('/');
            strategy = (slash == std::string::npos ? std::string() : out.substr(0, slash + 1)) + "strategy_" + std::to_string(i) + ".bin";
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
        else std::ofstream(out, std::ios::app) << line;   // the value first: the strategy may take a while
        std::fflush(stdout);
        if (!strategy.empty()) {
            const uint64_t n0 = solver.nodes;
            const auto t1 = std::chrono::steady_clock::now();
            std::ofstream f(strategy + ".tmp", std::ios::binary);
            Strategy st{solver, stop, f};
            const Yolah& y = tree.tasks[i];   // Black to move
            if (v == 1)  st.walk(y, Yolah::BLACK, 1);                                  // Black wins
            if (v == -1) st.walk(y, Yolah::WHITE, 1);                                  // White wins
            if (v == 0) { st.walk(y, Yolah::BLACK, 0); st.seen.clear(); st.walk(y, Yolah::WHITE, 0); }   // both hold
            f.close();
            const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            // an error leaves no strategy file but keeps the task's success: its value is right
            if (!st.error.empty()) { std::fprintf(stderr, "task %d: strategy: %s\n", i, st.error.c_str()); return 0; }
            std::rename((strategy + ".tmp").c_str(), strategy.c_str());
            std::printf("strategy: task %d, %llu positions (down to %d free squares), %llu checks, %.3g nodes, %.1f s\n", i,
                        (unsigned long long)st.records, stop, (unsigned long long)st.checks, double(solver.nodes - n0), s2);
        }
        return 0;
    }
    if (mode == "--check-strategy" && argc >= 5) {
        const int k = std::atoi(argv[2]), stop = std::atoi(argv[4]);
        std::mt19937_64 rng(std::strtoull(argv[3], nullptr, 10));
        Yolah y = start_position();
        for (int p = 0; p < k; p++) {
            Yolah::MoveList l;
            y.moves(l);
            if (l.size() == 1 && l[0] == Move::none()) break;
            y.play(l[rng() % l.size()]);
        }
        NormalPlaySolver::Options o;
        o.tt_bits = 24;
        NormalPlaySolver solver(o);
        int v = solver.solve(y);
        if (y.current_player() == Yolah::WHITE) v = -v;   // for Black from here on
        const std::string file = "/tmp/sixsix_check_strategy.bin";
        std::ofstream f(file, std::ios::binary);
        Strategy st{solver, stop, f};
        if (v == 1) st.walk(y, Yolah::BLACK, 1);
        if (v == -1) st.walk(y, Yolah::WHITE, 1);
        if (v == 0) { st.walk(y, Yolah::BLACK, 0); st.seen.clear(); st.walk(y, Yolah::WHITE, 0); }
        f.close();
        std::printf("%d free squares, value %+d for Black, %llu records, %llu checks%s%s\n", std::popcount(y.free_squares()), v,
                    (unsigned long long)st.records, (unsigned long long)st.checks, st.error.empty() ? "" : ", ERROR: ", st.error.c_str());
        // read back; each record checked by a fresh solver; the tree closed
        std::ifstream in(file, std::ios::binary);
        std::map<std::tuple<uint64_t, uint64_t, uint64_t, int>, Move> rec;
        uint64_t bb[3];
        uint8_t t[3];
        while (in.read(reinterpret_cast<char*>(bb), sizeof bb) && in.read(reinterpret_cast<char*>(t), 3))
            rec[{bb[0], bb[1], bb[2], t[0]}] = Move(Square(t[1]), Square(t[2]));
        NormalPlaySolver fresh(o);
        int bad = 0, open_ends = 0;
        for (auto& [key, m] : rec) {
            Yolah p;
            p.set_state(std::get<0>(key), std::get<1>(key), std::get<2>(key), 0, 0, uint16_t(std::get<3>(key)));
            const int side = std::get<3>(key), target = v == 0 ? 0 : 1;
            Yolah c = p;
            c.play(m);
            if (fresh.solve(c) > -target) bad++;   // the opponent must get at most −target
            // closure: after m, every opponent reply reaches a record of `side` (or the walk's end)
            Yolah::MoveList l;
            c.moves(l);
            for (Move r : l) {
                Yolah g = c;
                g.play(r);
                const bool end = std::popcount(g.free_squares()) <= stop || Strategy::blocked(g, 0) || Strategy::blocked(g, 1);
                if (!end && !rec.count({g.bitboard(Yolah::BLACK), g.bitboard(Yolah::WHITE), g.empty_bitboard(), side})) open_ends++;
            }
        }
        std::printf("check: %zu positions, %d wrong moves, %d open ends -> %s\n", rec.size(), bad, open_ends, bad || open_ends || !st.error.empty() ? "FAILED" : "ok");
        return bad || open_ends || !st.error.empty();
    }
    if (mode == "--combine" || mode == "--open") {
        std::map<int, int> val;                     // task → value for Black to move
        for (int a = 2; a < argc; a++) {
            std::ifstream f(argv[a]);
            for (std::string l; std::getline(f, l);) {
                std::istringstream ss(l);
                int i, v;
                if (ss >> i >> v) val[i] = v;
            }
        }
        if (mode == "--open") {
            std::set<int> open;
            for (size_t b = 0; b < tree.black.size(); b++) {
                const bool capped = std::any_of(tree.task[b].begin(), tree.task[b].end(),
                                                [&](int t) { auto it = val.find(t); return it != val.end() && it->second <= 0; });
                if (capped) continue;
                for (int t : tree.task[b])
                    if (!val.count(t)) open.insert(t);
            }
            for (int t : open) std::printf("%d ", t);
            std::printf("\n");
            return 0;
        }
        // White's value after each Black move: the best of its replies, −(Black's value there);
        // known when a reply wins for White, or when every reply is known. Before that, a reply
        // that holds the draw already bounds it: Black can no longer win with that move.
        int best = -2, unknown_moves = 0, capped = 0;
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
                        known ? (w == 1 ? "loss for Black" : w == 0 ? "draw" : "win for Black") : w == 0 ? "unknown, at best a draw for Black" : "unknown",
                        tree.task[b].size(), missing);
            if (known) best = std::max(best, -w);
            else unknown_moves++;
            if (w >= 0) capped++;
        }
        std::printf("Black first moves that can no longer win: %d of %zu\n", capped, tree.black.size());
        std::printf("%zu of %zu tasks solved; the start: ", val.size(), tree.tasks.size());
        if (best == 1) std::printf("WIN for Black (a winning first move is known)\n");
        else if (unknown_moves == 0) std::printf("%s\n", best == 0 ? "DRAW" : "LOSS for Black");
        else std::printf("not known yet (best known so far for Black: %s)\n", best == 0 ? "draw" : best == -1 ? "loss" : "none");
        return 0;
    }
    std::fprintf(stderr, "usage: sixsix_solve --list | --task I [--tt BITS] [--out FILE] | --combine FILE... | --open FILE...\n");
    return 1;
}
