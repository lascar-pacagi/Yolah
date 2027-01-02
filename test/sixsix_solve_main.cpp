// sixsix_solve_main.cpp — solving Baby Yolah, Yolah on the 6×6 board (named
// on 2026-12-03): the 8×8 board with a ring of holes around b2-g7 and the start reproduced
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
//   ./sixsix_solve --task I [--tt BITS] [--out F] [--value F] [--progress S]
//                                                 solve task I (Black to move); appends
//                                                 "I value nodes seconds" to F (or stdout), and
//                                                 writes it alone to the --value file at once
//                                                 (a stop during the policy keeps the solve);
//                                                 every S seconds (1800) a line "progress: …
//                                                 nodes" on stdout (the log)
//                 [--policy F] [--stop N] [--track M]
//                                                 then the policy down to N free squares (16),
//                                                 the opponent's mistakes followed at M free
//                                                 squares and fewer (0: never; sixsix_solve.sh track
//                                                 follows them afterwards, with --track-from),
//                                                 written to F (Policy below; default with --out:
//                                                 policy_I.bin next to it)
//   ./sixsix_solve --track-from POLICY --side black|white --out F [--track M] [--stop N] [--tt BITS]
//                                                 the policy that punishes, for this side alone: POLICY
//                                                 (one with no mistake followed) walked again, each
//                                                 reply of the opponent tested (--track M: at M free
//                                                 squares and fewer only): does it lose? Then the win
//                                                 is played from there.
//                                                 Down to N free squares (18: below, the
//                                                 application's solver sees every mistake). The
//                                                 tests alone are searched, minutes each: nothing
//                                                 of the task is solved again. Written to F.part as
//                                                 it goes, renamed F at the end: a run stopped at
//                                                 any time goes on from F.part
//   ./sixsix_solve --convert DIR                  the older strategy_I.bin (27-byte records, 2026-12-05
//                                                 to 12-08) to policy_I.bin: the same walk with no
//                                                 mistake followed, the value byte added
//   ./sixsix_solve --check-policy K SEED STOP [--track M] [--no-check]
//                                                 the policy's check on a smaller position: K
//                                                 random plies from the start, solved, its policy
//                                                 down to STOP free squares, then every record
//                                                 checked by a fresh solver (its value, its move
//                                                 keeps it), the trees closed (every opponent move
//                                                 leads to a stored position or to the walk's end);
//                                                 --no-check: the cost alone
//   ./sixsix_solve --combine F...                 the results back up the tree (minimax): each
//                                                 Black first move's value, and the start's
//   ./sixsix_solve --open F...                    the tasks that decide the start's value, not
//                                                 solved yet, one line (sixsix_solve.sh prioritize):
//                                                 every one under the Black first moves that can
//                                                 still win (no White reply holds the draw yet),
//                                                 and the missing ones of the first move closest
//                                                 to a proven value (the fewest missing)
//   ./sixsix_solve --top DIR                      the first two plies of the policies, from the
//                                                 values (DIR/task_*.txt): each Black first move's
//                                                 value, White's mistakes and best replies there;
//                                                 Black's first move (the best, then the largest
//                                                 share of White's mistakes); the tasks each side
//                                                 plays through, for sixsix_solve.sh track
//   ./sixsix_solve --table DIR FILE [--cut N]     the strategy in one file for the application
//                                                 (player/baby_table.h), from the values and the
//                                                 policies of DIR: the positions with more than N
//                                                 free squares (18). Tasks may be missing: it says
//                                                 what is, and chooses first moves that do without
//   ./sixsix_solve --check-table FILE [LEAVES]    follows each side's strategy against every move of
//                                                 the opponent down to the cut (an answer every
//                                                 time, its promise never lowered), then asks the
//                                                 exact solver about LEAVES positions reached (200);
//                                                 [--exact] and about every position where the strategy
//                                                 moves: one worth more than its promise is a mistake of
//                                                 the opponent not seen (small games)
//
// Everywhere, --from K SEED: the start is replaced by the position after K random moves (even), to try
// the whole chain on a small game (test/sixsix_table_check.sh).
//
// Values are for the side to move: +1 win, 0 draw, −1 loss. A local measure (2026-12-03,
// positions k plies in): median nodes 6 M at 20 free squares, about 230 M at 22, ×6 per free
// square → about 10^10 nodes per task (26 free squares), an hour or so on one thread.
#include "baby_strategy.h"
#include "normal_play_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <atomic>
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
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ── The policy (the weak solution is the value AND how to play it) ─────────────
// After the solve, while the table still holds much of the proof, the tree is walked down to
// `stop` free squares (16: below that, a solver finds the move live at once), for the side S
// that gets the task's value: the winner, or both sides of a draw (each holding it). At S's
// positions one move, at the opponent's every reply: the opponent's mistakes are in the tree.
// The value t S plays for follows the game: after an opponent's reply, if S now gets more
// (a mistake in a drawn line), S plays for the win from there (a null-window test per reply;
// only at positions with at most `track_max` free squares, the test costing a search of its
// own where the proof did not go: above, S keeps the value it had). S's move: the table's
// (mapped back from the canonical frame), checked with a null window, else the next one,
// those leaving the fewest replies first. Positions where a side is blocked are not stored:
// the result is then decided whatever is played.
// The file: one record per position of S, 28 bytes, little endian: Black's, White's and the
// holes' bitboards (3 × uint64, a1 = bit 0), the side to move (0 Black, 1 White), the move's
// from and to squares (uint8 each), the value S plays for (int8: +1, 0). Both sides' records in
// one file for a draw (told apart by the side to move). The positions are the real ones of the
// task's tree (no symmetry applied: the task is the representative of its class).
struct Policy {
    NormalPlaySolver& solver;
    int stop;
    int track_max;
    std::ofstream& out;
    uint64_t records = 0, checks = 0, tracks = 0, raised = 0;
    std::unordered_set<uint64_t> seen;   // positions already expanded (the tree has transpositions)
    // Moves found before, by position: they keep their value, nothing to search again (--track-from).
    struct Found { Move move; int value; };
    using Moves = std::unordered_map<uint64_t, Found>;
    Moves base;                          // the policy with no mistake followed
    Moves written;                       // this policy, as far as a run stopped before wrote it

    static Moves read(const std::string& file) {
        Moves m;
        std::ifstream in(file, std::ios::binary);
        uint64_t bb[3];
        uint8_t t[4];
        while (in.read(reinterpret_cast<char*>(bb), sizeof bb) && in.read(reinterpret_cast<char*>(t), 4)) {
            Yolah y;
            y.set_state(bb[0], bb[1], bb[2], 0, 0, t[0]);
            m[hash(y)] = {Move(Square(t[1]), Square(t[2])), int8_t(t[3])};
        }
        return m;
    }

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
    static bool end(const Yolah& y, int stop) {
        return std::popcount(y.free_squares()) <= stop || blocked(y, Yolah::BLACK) || blocked(y, Yolah::WHITE);
    }
    void write(const Yolah& y, Move m, int t) {
        const uint64_t bb[3] = {y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard()};
        out.write(reinterpret_cast<const char*>(bb), sizeof bb);
        const uint8_t b[4] = {uint8_t(y.current_player()), uint8_t(m.from_sq()), uint8_t(m.to_sq()), uint8_t(int8_t(t))};
        out.write(reinterpret_cast<const char*>(b), 4).flush();   // what is found is kept, whenever the run stops
        records++;
    }
    // S's move at y (S to move, S gets at least t): the table's, then the fewest replies first
    Move choose(const Yolah& y, int t) {
        Yolah::MoveList l;
        y.moves(l);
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
            if (!solver.at_least(c, 1 - t)) return m;   // the opponent gets at most −t
        }
        return Move::none();
    }
    // returns false on a bug (no move keeps the value the solve gave)
    bool walk(const Yolah& y, int side, int t) {
        if (end(y, stop)) return true;
        if (!seen.insert(hash(y)).second) return true;
        Yolah::MoveList l;
        y.moves(l);
        if (int(y.current_player()) == side) {
            Move m = Move::none();
            const auto w = written.find(hash(y));
            if (w != written.end()) m = w->second.move;
            else {
                const auto b = base.find(hash(y));
                m = b != base.end() && b->second.value >= t ? b->second.move : choose(y, t);
                if (m == Move::none()) return false;
                write(y, m, t);
            }
            Yolah c = y;
            c.play(m);
            return walk(c, side, t);
        }
        for (Move m : l) {
            Yolah c = y;
            c.play(m);
            if (!end(c, stop) && seen.count(hash(c))) continue;
            int nt = t;
            const auto w = written.find(hash(c));
            if (w != written.end()) nt = w->second.value;       // tested by the run before
            else if (t < 1 && !end(c, stop) && std::popcount(c.free_squares()) <= track_max) {   // an opponent's mistake?
                tracks++;
                if (solver.at_least(c, t + 1)) { nt = t + 1; raised++; }
            }
            if (!walk(c, side, nt)) return false;
        }
        return true;
    }
    // the policies of y's value v for Black (Black to move at y): the winner's, or both for a draw
    bool run(const Yolah& y, int v) {
        if (v == 1) return walk(y, Yolah::BLACK, 1);
        if (v == -1) return walk(y, Yolah::WHITE, 1);
        if (!walk(y, Yolah::BLACK, 0)) return false;
        seen.clear();
        return walk(y, Yolah::WHITE, 0);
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

std::string name(int s) { return {char('a' + s % 8), char('1' + s / 8)}; }

// The tree two plies deep: Black's moves, White's replies, the task of each leaf.
struct Tree {
    std::vector<Move> black;                       // Black's moves from the start
    std::vector<std::vector<Move>> white;          // White's replies after each
    std::vector<std::vector<int>> task;            // the task of each (move, reply); −1: White passes (none here)
    std::vector<Yolah> tasks;                      // one position per class, Black to move
};
Tree build_tree(const Yolah& s) {
    Tree t;
    Yolah::MoveList bl;
    s.moves(bl);
    std::map<std::array<uint64_t, 3>, int> index;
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
            const auto k = baby::smallest(b).bb;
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
    Yolah start = start_position();
    for (int a = 1; a + 2 < argc; a++)
        if (!std::strcmp(argv[a], "--from")) {
            std::mt19937_64 rng(std::strtoull(argv[a + 2], nullptr, 10));
            for (int p = std::atoi(argv[a + 1]); p > 0; p--) {
                Yolah::MoveList l;
                start.moves(l);
                start.play(l[rng() % l.size()]);
            }
            std::copy(argv + a + 3, argv + argc, argv + a);
            argc -= 3;
            break;
        }
    const Tree tree = build_tree(start);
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
        int tt = 27, progress = 1800, stop = 16, track_max = 0;
        std::string out, policy, value;
        for (int a = 3; a + 1 < argc; a += 2) {
            if (!std::strcmp(argv[a], "--tt")) tt = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--out")) out = argv[a + 1];
            else if (!std::strcmp(argv[a], "--value")) value = argv[a + 1];
            else if (!std::strcmp(argv[a], "--progress")) progress = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--policy")) policy = argv[a + 1];
            else if (!std::strcmp(argv[a], "--stop")) stop = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--track")) track_max = std::atoi(argv[a + 1]);
        }
        // The policy by default next to the value: results/policy_I.bin
        if (policy.empty() && !out.empty()) {
            const size_t slash = out.rfind('/');
            policy = (slash == std::string::npos ? std::string() : out.substr(0, slash + 1)) + "policy_" + std::to_string(i) + ".bin";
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
        const Yolah& y = tree.tasks[i];   // Black to move
        const int v = solver.solve(y);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char line[128];
        std::snprintf(line, sizeof line, "%d %d %llu %.1f\n", i, v, (unsigned long long)solver.nodes, sec);
        if (out.empty()) std::fputs(line, stdout);
        else std::ofstream(out, std::ios::app) << line;
        // --value F: the value alone, written at once (F.tmp, then renamed): a stop during the
        // policy (a time limit, a maintenance) keeps the solve
        if (!value.empty()) {
            std::ofstream(value + ".tmp") << line;
            std::rename((value + ".tmp").c_str(), value.c_str());
        }
        std::fflush(stdout);
        int rc = 0;
        if (!policy.empty()) {
            const uint64_t n0 = solver.nodes;
            const auto t1 = std::chrono::steady_clock::now();
            std::ofstream f(policy + ".tmp", std::ios::binary);
            Policy pol{solver, stop, track_max, f};
            const bool ok = pol.run(y, v);
            f.close();
            const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            // a bug leaves no policy file but keeps the task's success: its value is right
            if (!ok) std::fprintf(stderr, "task %d: policy: no move keeps the value\n", i);
            else {
                std::rename((policy + ".tmp").c_str(), policy.c_str());
                std::printf("policy: task %d, %llu positions (down to %d free squares), %llu checks, %llu mistakes tested (at most %d free squares), %llu found, %.3g nodes, %.1f s\n",
                            i, (unsigned long long)pol.records, stop, (unsigned long long)pol.checks, (unsigned long long)pol.tracks, track_max,
                            (unsigned long long)pol.raised, double(solver.nodes - n0), s2);
            }
        }
        { std::lock_guard lk(mu); done = true; }
        cv.notify_all();
        watcher.join();
        return rc;
    }
    if (mode == "--track-from" && argc >= 5) {
        const std::string from = argv[2];
        std::string out, side;
        int tt = 27, stop = 18, track_max = 64;                    // (64: every mistake)
        for (int a = 3; a + 1 < argc; a += 2) {
            if (!std::strcmp(argv[a], "--out")) out = argv[a + 1];
            else if (!std::strcmp(argv[a], "--side")) side = argv[a + 1];
            else if (!std::strcmp(argv[a], "--tt")) tt = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--stop")) stop = std::atoi(argv[a + 1]);
            else if (!std::strcmp(argv[a], "--track")) track_max = std::atoi(argv[a + 1]);
        }
        // the root: the record of Black to move with the most free squares; the task's value: a draw has records at 0
        std::ifstream in(from, std::ios::binary);
        Yolah root;
        int most = -1, value = 1;
        uint64_t bb[3];
        uint8_t t[4];
        while (in.read(reinterpret_cast<char*>(bb), sizeof bb) && in.read(reinterpret_cast<char*>(t), 4)) {
            value = std::min<int>(value, int8_t(t[3]));
            const int free = 64 - std::popcount(bb[0] | bb[1] | bb[2]);
            if (t[0] == Yolah::BLACK && free > most) { most = free; root.set_state(bb[0], bb[1], bb[2], 0, 0, 0); }
        }
        if (side != "black" && side != "white") { std::fprintf(stderr, "--track-from: --side black or white\n"); return 1; }
        if (out.empty() || !in.is_open()) { std::fprintf(stderr, "--track-from: no output, or no %s\n", from.c_str()); return 1; }
        if (value == 1) {                                          // won already: every mistake only adds to the win
            std::filesystem::copy_file(from, out, std::filesystem::copy_options::overwrite_existing);
            std::printf("a won task: nothing to follow\n");
            return 0;
        }
        const std::string part = out + ".part";
        if (std::filesystem::exists(part)) std::filesystem::resize_file(part, std::filesystem::file_size(part) / 28 * 28);   // a record cut by the stop
        NormalPlaySolver::Options o;
        o.tt_bits = tt;
        NormalPlaySolver solver(o);
        std::ofstream f(part, std::ios::binary | std::ios::app);
        Policy pol{solver, stop, track_max, f};
        pol.base = Policy::read(from);
        pol.written = Policy::read(part);
        std::printf("%zu positions of the policy, %zu already written by a run before\n", pol.base.size(), pol.written.size());
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<bool> done{false};
        std::thread watcher([&] {                                  // every 30 minutes, where it is
            for (int s = 1; !done; s++) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                if (s % 1800) continue;
                std::printf("progress: %.1f h, %llu positions, %llu replies tested, %llu mistakes, %.3g nodes\n", s / 3600.0, (unsigned long long)pol.records,
                            (unsigned long long)pol.tracks, (unsigned long long)pol.raised, double(solver.nodes));
                std::fflush(stdout);
            }
        });
        const bool ok = pol.walk(root, side == "black" ? Yolah::BLACK : Yolah::WHITE, 0);
        done = true;
        watcher.join();
        f.close();
        if (!ok || !f) { std::fprintf(stderr, "--track-from: no move keeps the value, or the disk is full\n"); return 1; }
        std::filesystem::rename(part, out);
        std::printf("%llu positions, %llu replies tested, %llu mistakes, %.3g nodes, %.1f s\n", (unsigned long long)(pol.records + pol.written.size()),
                    (unsigned long long)pol.tracks, (unsigned long long)pol.raised, double(solver.nodes),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return 0;
    }
    if (mode == "--check-policy" && argc >= 5) {
        const int k = std::atoi(argv[2]), stop = std::atoi(argv[4]);
        int track_max = 22;
        bool no_check = false;
        for (int a = 5; a < argc; a++) {
            if (!std::strcmp(argv[a], "--no-check")) no_check = true;
            else if (!std::strcmp(argv[a], "--track") && a + 1 < argc) track_max = std::atoi(argv[++a]);
        }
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
        const auto t0 = std::chrono::steady_clock::now();
        int v = solver.solve(y);
        const double s1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (y.current_player() == Yolah::WHITE) v = -v;   // for Black
        const uint64_t n0 = solver.nodes;
        const std::string file = "/tmp/sixsix_check_policy_" + std::to_string(getpid()) + ".bin";   // one per run: checks may run side by side
        std::ofstream f(file, std::ios::binary);
        Policy pol{solver, stop, track_max, f};
        // run() takes Black to move: from White to move, the sides as the value say
        bool ok;
        if (v == 1) ok = pol.walk(y, Yolah::BLACK, 1);
        else if (v == -1) ok = pol.walk(y, Yolah::WHITE, 1);
        else { ok = pol.walk(y, Yolah::BLACK, 0); pol.seen.clear(); ok = ok && pol.walk(y, Yolah::WHITE, 0); }
        f.close();
        const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - s1;
        std::printf("%d free squares, value %+d for Black; solve %.3g nodes %.1f s; policy %llu records, %llu checks, %llu mistakes tested, %llu found, %.3g nodes, %.1f s%s\n",
                    std::popcount(y.free_squares()), v, double(n0), s1, (unsigned long long)pol.records, (unsigned long long)pol.checks,
                    (unsigned long long)pol.tracks, (unsigned long long)pol.raised, double(solver.nodes - n0), s2, ok ? "" : ", ERROR: no move keeps the value");
        if (no_check) { std::remove(file.c_str()); return !ok; }   // the cost alone
        // read back; each record checked by a fresh solver: its value (exact where mistakes are
        // tracked, at least that above), its move keeps it; the trees closed
        std::ifstream in(file, std::ios::binary);
        std::map<std::tuple<uint64_t, uint64_t, uint64_t, int>, std::pair<Move, int>> rec;
        uint64_t bb[3];
        uint8_t t[4];
        while (in.read(reinterpret_cast<char*>(bb), sizeof bb) && in.read(reinterpret_cast<char*>(t), 4))
            rec[{bb[0], bb[1], bb[2], t[0]}] = {Move(Square(t[1]), Square(t[2])), int(int8_t(t[3]))};
        std::remove(file.c_str());
        NormalPlaySolver fresh(o);
        int bad_value = 0, bad_move = 0, open_ends = 0;
        for (auto& [key, mv] : rec) {
            const auto [m, val] = mv;
            Yolah p;
            p.set_state(std::get<0>(key), std::get<1>(key), std::get<2>(key), 0, 0, uint16_t(std::get<3>(key)));
            const int exact = fresh.solve(p);
            // exact where the mistakes are tracked (and at the root), at least the value above
            if (std::popcount(p.free_squares()) <= track_max ? exact != val : exact < val) bad_value++;
            Yolah c = p;
            c.play(m);
            if (-fresh.solve(c) < val) bad_move++;
            // closure: after m, every opponent reply reaches a record of this side (or the end)
            Yolah::MoveList l;
            c.moves(l);
            for (Move r : l) {
                Yolah g = c;
                g.play(r);
                if (!Policy::end(g, stop) && !rec.count({g.bitboard(Yolah::BLACK), g.bitboard(Yolah::WHITE), g.empty_bitboard(), std::get<3>(key)}))
                    open_ends++;
            }
        }
        const bool failed = !ok || bad_value || bad_move || open_ends;
        std::printf("check: %zu positions, %d wrong values, %d moves below their value, %d open ends -> %s\n",
                    rec.size(), bad_value, bad_move, open_ends, failed ? "FAILED" : "ok");
        return failed;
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
            // the first move closest to a proven value: every reply solved but the fewest
            int closest = -1, fewest = 1 << 30;
            for (size_t b = 0; b < tree.black.size(); b++) {
                int missing = 0;
                for (int t : tree.task[b]) missing += !val.count(t);
                if (missing > 0 && missing < fewest) { fewest = missing; closest = int(b); }
            }
            if (closest >= 0)
                for (int t : tree.task[closest])
                    if (!val.count(t)) open.insert(t);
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
        else if (best == 0 && capped == int(tree.black.size()))   // a drawn move known, none can still win
            std::printf("DRAW (a drawn first move is known and no first move can still win)\n");
        else std::printf("not known yet (best known so far for Black: %s)\n", best == 0 ? "draw" : best == -1 ? "loss" : "none");
        return 0;
    }
    if (mode == "--convert" && argc >= 3) {
        // strategy_I.bin, written by the walk before 2026-12-08: Policy's walk with no mistake
        // followed (S plays for the task's value all along): each record gets that value.
        const std::string dir = argv[2];
        int converted = 0;
        for (size_t i = 0; i < tree.tasks.size(); i++) {
            const std::string base = dir + "/", n = std::to_string(i);
            std::ifstream task(base + "task_" + n + ".txt"), in(base + "strategy_" + n + ".bin", std::ios::binary);
            int a, v;
            if (!(task >> a >> v) || !in || std::filesystem::exists(base + "policy_" + n + ".bin")) continue;
            const int8_t t = int8_t(v == 0 ? 0 : 1);   // the winner plays for the win, both sides of a draw for the draw
            std::ofstream out(base + "policy_" + n + ".bin.tmp", std::ios::binary);
            char r[27];
            uint64_t records = 0;
            while (in.read(r, 27)) { out.write(r, 27); out.write(reinterpret_cast<const char*>(&t), 1); records++; }
            out.close();
            std::filesystem::rename(base + "policy_" + n + ".bin.tmp", base + "policy_" + n + ".bin");
            std::printf("task %zu: %llu records\n", i, (unsigned long long)records);
            converted++;
        }
        std::printf("%d strategies converted\n", converted);
        return 0;
    }
    if (mode == "--top" && argc >= 3) {
        // The first two plies of the policies, from the tasks' values (Black to move at each).
        const std::string dir = argv[2];
        std::map<int, int> val;
        for (size_t i = 0; i < tree.tasks.size(); i++) {
            std::ifstream f(dir + "/task_" + std::to_string(i) + ".txt");
            int a, v;
            if (f >> a >> v) val[int(i)] = v;
        }
        // After each Black first move: its value (White's best reply), White's optimal replies
        // (any of them is White's policy there: each task holds White's moves when it is a draw
        // or a win for White), and White's mistakes (replies that leave Black more).
        std::vector<int> value(tree.black.size(), 2), mistakes(tree.black.size(), 0);
        std::vector<bool> known(tree.black.size(), true);   // every reply's task solved
        std::set<int> played[2];                            // the tasks Black's, White's policy goes through
        bool complete = true;
        for (size_t b = 0; b < tree.black.size(); b++) {
            for (int t : tree.task[b]) {
                if (!val.count(t)) { known[b] = false; complete = false; continue; }
                value[b] = std::min(value[b], val[t]);
            }
            // White's reply: an optimal one, the one leaving Black the fewest moves (Black's
            // mistakes there would need the values three plies deep, not computed), then the first
            // task: the same one after two symmetric first moves
            int reply = -1;
            std::pair<int, int> fewest{1 << 30, 0};
            for (size_t r = 0; r < tree.task[b].size(); r++) {
                const int t = tree.task[b][r];
                if (!val.count(t)) continue;
                if (val[t] > value[b]) { mistakes[b]++; continue; }
                Yolah::MoveList l;
                tree.tasks[t].moves(l);
                if (std::pair<int, int>{int(l.size()), t} < fewest) { fewest = {int(l.size()), t}; reply = int(r); }
            }
            const Move m = tree.black[b];
            std::printf("%s-%s: value %s%s for Black, White's mistakes %d of %zu", name(m.from_sq()).c_str(), name(m.to_sq()).c_str(),
                        known[b] || value[b] == 2 ? "" : "at most ", value[b] == 2 ? "?" : value[b] == 1 ? "+1" : value[b] == 0 ? "0" : "-1",
                        mistakes[b], tree.task[b].size());
            if (reply >= 0 && value[b] <= 0) {   // White's policy goes on in that task (a draw, or a win for White)
                const Move w = tree.white[b][reply];
                std::printf("; White plays %s-%s (task %d)", name(w.from_sq()).c_str(), name(w.to_sq()).c_str(), tree.task[b][reply]);
                played[Yolah::WHITE].insert(tree.task[b][reply]);
            }
            std::printf("\n");
        }
        // Black's first move: among the best known (every reply solved), the largest share of
        // White's mistakes, then the most
        int best = -1;
        auto score = [&](size_t x) { return std::tuple<int, double, int>{value[x], double(mistakes[x]) / tree.task[x].size(), mistakes[x]}; };
        for (size_t b = 0; b < tree.black.size(); b++)
            if (known[b] && (best < 0 || score(b) > score(size_t(best)))) best = int(b);
        if (best >= 0) {
            const Move m = tree.black[best];
            std::printf("Black's first move: %s-%s (value %+d, White's mistakes %d of %zu)%s\n", name(m.from_sq()).c_str(), name(m.to_sq()).c_str(),
                        value[best], mistakes[best], tree.task[best].size(), complete ? "" : "; not every task known yet: a better one may come");
            if (value[best] >= 0) played[Yolah::BLACK].insert(tree.task[best].begin(), tree.task[best].end());   // Black's policy goes on in every reply's task
        } else std::printf("Black's first move: none with every reply solved yet\n");
        // the tasks the program plays through, for sixsix_solve.sh track (the mistakes followed there)
        for (const int side : {Yolah::BLACK, Yolah::WHITE}) {
            std::printf("tasks %s plays:", side == Yolah::BLACK ? "Black" : "White");
            for (int t : played[side]) std::printf(" %d", t);
            std::printf("\n");
        }
        return 0;
    }
    if (mode == "--table" && argc >= 4) {
        const std::string dir = argv[2];
        baby::Table table;
        table.start = start;
        if (argc >= 6 && !std::strcmp(argv[4], "--cut")) table.cut = std::atoi(argv[5]);
        std::vector<int> val(tree.tasks.size(), 2);                // 2: not solved yet
        std::vector<bool> ready(tree.tasks.size(), false);         // its policy is there
        int tracked = 0;
        std::unordered_map<uint64_t, uint16_t> records;            // key → move and promise
        // A position may come from several tasks: the larger promise is kept (any record keeps its own).
        auto add = [&](const Yolah& y, Move m, int promise) {
            const baby::Image i = baby::smallest(y);
            const Move im = baby::sym(m, i.k);
            const uint16_t r = uint16_t(im.from_sq() | im.to_sq() << 6 | promise << 12);
            const auto [it, fresh] = records.emplace(baby::key(i, y.current_player()), r);
            if (!fresh && it->second >> 12 < promise) it->second = r;
        };
        for (size_t i = 0; i < tree.tasks.size(); i++) {
            std::ifstream f(dir + "/task_" + std::to_string(i) + ".txt");
            int a, v;
            if (!(f >> a >> v)) continue;
            val[i] = v;
            table.values.push_back({baby::key(baby::smallest(tree.tasks[i]), Yolah::BLACK), int8_t(v)});
            // The policy, then those that punish, one a side, when they are there: after a mistake of the
            // opponent they promise more, and `add` keeps them.
            for (const char* kind : {"", "_black", "_white"}) {
                std::ifstream in(dir + (*kind ? "/tracked_" : "/policy_") + std::to_string(i) + kind + ".bin", std::ios::binary);
                if (!in) continue;
                if (*kind) tracked++;
                else ready[i] = true;
                uint64_t bb[3];
                uint8_t t[4];
                while (in.read(reinterpret_cast<char*>(bb), sizeof bb) && in.read(reinterpret_cast<char*>(t), 4)) {
                    if (64 - std::popcount(bb[0] | bb[1] | bb[2]) <= table.cut) continue;
                    Yolah y;
                    y.set_state(bb[0], bb[1], bb[2], 0, 0, t[0]);
                    add(y, Move(Square(t[1]), Square(t[2])), int8_t(t[3]));
                }
            }
        }
        const auto missing = [&](const std::vector<int>& tasks) { return std::count_if(tasks.begin(), tasks.end(), [&](int t) { return !ready[t]; }); };
        // White's answer to each first move: the best result for White among the tasks that are ready, then the
        // one that leaves Black the fewest moves, then the first task (as --top).
        int unanswered = 0;
        for (size_t b = 0; b < tree.black.size(); b++) {
            Yolah y = start;
            y.play(tree.black[b]);
            std::tuple<int, size_t, int, size_t> best{2, 0, 0, 0};
            for (size_t r = 0; r < tree.task[b].size(); r++) {
                const int t = tree.task[b][r];
                if (!ready[t]) continue;
                Yolah::MoveList l;
                tree.tasks[t].moves(l);
                best = std::min(best, std::tuple<int, size_t, int, size_t>{val[t], l.size(), t, r});
            }
            if (std::get<0>(best) <= 0) add(y, tree.white[b][std::get<3>(best)], -std::get<0>(best));
            else if (std::get<0>(best) == 2 || missing(tree.task[b])) { unanswered++; std::printf("no answer of White yet to %s-%s\n", name(tree.black[b].from_sq()).c_str(), name(tree.black[b].to_sq()).c_str()); }
        }
        // Black's first move: every reply ready, the best result, then the largest share of White's mistakes.
        std::tuple<int, double, int> best{-2, 0, -1};
        size_t fewest = tree.tasks.size();
        for (size_t b = 0; b < tree.black.size(); b++) {
            const auto& tasks = tree.task[b];
            fewest = std::min(fewest, size_t(missing(tasks)));
            if (missing(tasks)) continue;
            int v = 1, mistakes = 0;
            for (int t : tasks) v = std::min(v, val[t]);
            for (int t : tasks) mistakes += val[t] > v;
            best = std::max(best, std::tuple<int, double, int>{v, double(mistakes) / double(tasks.size()), int(b)});
        }
        if (std::get<2>(best) < 0) {
            std::printf("no first move of Black with all its policies yet (the closest misses %zu): no table\n", fewest);
            return 1;
        }
        const Move first = tree.black[std::get<2>(best)];
        if (std::get<0>(best) >= 0) add(start, first, std::get<0>(best));
        // Of all these records, those the strategy meets from the start: one move where it plays, every reply
        // where the opponent does (the other tasks are only there for the values that chose its first moves).
        std::unordered_set<uint64_t> met;
        for (const int side : {Yolah::BLACK, Yolah::WHITE}) {
            std::unordered_set<uint64_t> walked;
            auto walk = [&](auto&& self, const Yolah& y) -> void {
                if (Policy::blocked(y, Yolah::BLACK) || Policy::blocked(y, Yolah::WHITE) || std::popcount(y.free_squares()) <= table.cut) return;
                const baby::Image i = baby::smallest(y);
                const uint64_t k = baby::key(i, y.current_player());
                if (!walked.insert(k).second) return;
                Yolah::MoveList l;
                y.moves(l);
                if (int(y.current_player()) == side) {
                    const auto it = records.find(k);
                    if (it == records.end()) return;         // no policy yet: --check-table counts these positions
                    met.insert(k);
                    const Move m = baby::sym(Move(Square(it->second & 63), Square(it->second >> 6 & 63)), i.k);
                    Yolah c = y;
                    c.play(m);
                    self(self, c);
                } else for (Move m : l) { Yolah c = y; c.play(m); self(self, c); }
            };
            walk(walk, start);
        }
        for (uint64_t k : met) table.records.push_back({k, records.at(k)});
        std::sort(table.records.begin(), table.records.end(), [](auto& a, auto& b) { return a.key < b.key; });
        table.save(argv[3]);
        std::printf("%zu values, %zd policies of %zu (and %d that punish), %zu records met from the start of %zu (more than %d free squares), %.1f MB; Black starts with %s-%s (%+d)%s\n",
                    table.values.size(), std::count(ready.begin(), ready.end(), true), tree.tasks.size(), tracked, table.records.size(), records.size(), table.cut,
                    double(std::filesystem::file_size(argv[3])) / 1e6, name(first.from_sq()).c_str(), name(first.to_sq()).c_str(), std::get<0>(best),
                    unanswered ? "; White's strategy is NOT complete" : "");
        return 0;
    }
    if (mode == "--check-table" && argc >= 3) {
        BabyStrategy strategy(argv[2]);
        const size_t sample = argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : 200;
        const bool exact = argc >= 5 && !std::strcmp(argv[4], "--exact");
        int errors = 0;
        std::mt19937_64 rng(1);
        for (const int side : {Yolah::BLACK, Yolah::WHITE}) {
            std::unordered_map<uint64_t, int> seen;                  // position → the promise it was reached with
            std::vector<std::pair<Yolah, int>> leaves;
            size_t positions = 0, holes = 0, lowered = 0, decided = 0, unseen = 0;
            NormalPlaySolver::Options o;
            NormalPlaySolver solver(o);
            bool lost = false;
            // y: a position of the strategy, promise: what `side` was promised on the way
            auto follow = [&](auto&& self, const Yolah& y, int promise) -> void {
                if (Policy::blocked(y, Yolah::BLACK) || Policy::blocked(y, Yolah::WHITE)) { decided++; leaves.push_back({y, promise}); return; }
                if (std::popcount(y.free_squares()) <= strategy.cut()) { leaves.push_back({y, promise}); return; }
                const auto [it, fresh] = seen.emplace(Policy::hash(y), promise);
                if (!fresh && it->second >= promise) return;
                it->second = promise;
                Yolah::MoveList l;
                y.moves(l);
                if (int(y.current_player()) != side) {
                    for (Move m : l) { Yolah c = y; c.play(m); self(self, c, promise); }
                    return;
                }
                positions++;
                const auto a = strategy.answer(y);
                if (!a) {
                    if (promise >= 0) holes++;
                    else lost = true;                                // White after a first move that wins: nothing promised
                    return;
                }
                if (a->promise < promise) lowered++;
                unseen += exact && solver.solve(y) > a->promise;
                if (std::find(l.begin(), l.end(), a->move) == l.end()) { holes++; return; }
                Yolah c = y;
                c.play(a->move);
                self(self, c, a->promise);
            };
            // Nothing is promised before the strategy's own first move: each answer there says what it keeps.
            follow(follow, strategy.start(), -1);
            std::shuffle(leaves.begin(), leaves.end(), rng);
            size_t below = 0, n = std::min(sample, leaves.size());
            for (size_t i = 0; i < n; i++) {
                const Yolah& y = leaves[i].first;
                below += (int(y.current_player()) == side ? 1 : -1) * solver.solve(y) < leaves[i].second;
            }
            std::printf("%s: %zu positions answered, %zu ends reached, %zu missing answers, %zu promises lowered, %zu broken of %zu checked%s\n",
                        side == Yolah::BLACK ? "Black" : "White", positions, leaves.size(), holes, lowered, below, n,
                        lost ? "; a position with no answer and no promise" : "");
            if (exact) std::printf("    %zu positions worth more than their promise\n", unseen);
            errors += holes + lowered + below > 0;
        }
        std::printf("check: %s\n", errors ? "FAILED" : "ok");
        return errors;
    }
    std::fprintf(stderr, "usage: sixsix_solve --list | --task I [--tt BITS] [--out FILE] [--policy FILE] [--stop N] | --check-policy K SEED STOP [--no-check] | --combine FILE... | --open FILE... | --top DIR | --convert DIR | --table DIR FILE [--cut N] | --check-table FILE [LEAVES] [--exact]\n");
    return 1;
}
