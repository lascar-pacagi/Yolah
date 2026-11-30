// solve_growth_main.cpp — how fast does the exact solver's cost grow with the number of
// free squares? (doc/solving.qmd, "How to find out": the factor per free square decides
// whether Yolah can be weakly solved.)
//
//   ./solve_growth GAMES_DIR FREE COUNT OUT.txt [--threads T] [--timeout-s S] [--exact 0/1]
//                  [--tt-bits B] [--seed N]
//
// Takes one position with FREE free squares from each of COUNT games of GAMES_DIR (the
// 2025 self-play games of data/games: record = nb moves, nb random moves, (from, to) per
// move, black score, white score; the games shuffled with the seed), the scores less
// their minimum (the pass rule needs who leads). Solves each one with the endgame solver
// (player/endgame_solver.h, the options of the application: regions, one private move,
// region bounds; win / draw / loss unless --exact 1), one position per thread, each
// thread its own solver and table, and appends one line per position to OUT.txt:
//   free index solved value nodes milliseconds
// (value: the final score difference for the side to move, its sign only in win/draw/loss)
// (solved 0: stopped at the timeout, nodes and time so far). Positions already in OUT.txt
// (same index) are skipped: a task started again goes on where it stopped.
#include "endgame_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: solve_growth GAMES_DIR FREE COUNT OUT.txt [--threads T] [--timeout-s S] [--exact 0/1] [--tt-bits B] [--seed N]\n");
        return 1;
    }
    magic::init();
    zobrist::init();
    const std::string dir = argv[1], out_path = argv[4];
    const int F = std::atoi(argv[2]), count = std::atoi(argv[3]);
    int threads = 1, exact = 0, tt_bits = 22;
    double timeout_s = 3600;
    uint64_t seed = 7;
    for (int i = 5; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--timeout-s")) timeout_s = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--exact")) exact = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--tt-bits")) tt_bits = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::stoull(argv[i + 1]);
    }
    // The positions: the first one with F free squares of each game, in a shuffled game order.
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file()) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::mt19937_64 rng(seed);
    std::shuffle(files.begin(), files.end(), rng);
    std::vector<Yolah> pos;
    for (const std::string& path : files) {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (size_t i = 0; i + 1 < d.size() && int(pos.size()) < count;) {
            const int nb = d[i];
            if (i + 2 * nb + 4 > d.size()) break;
            Yolah y;
            for (int k = 0; k < nb && !y.game_over(); k++) {
                if (std::popcount(y.free_squares()) == F) {
                    Yolah p = y;   // the scores as they are less their minimum (the pass rule needs who leads)
                    const auto [b, w] = y.score();
                    const uint16_t m = std::min(b, w);
                    p.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), uint16_t(b - m), uint16_t(w - m), y.nb_plies());
                    if (!p.game_over()) pos.push_back(p);
                    break;
                }
                y.play(Move(Square(d[i + 2 + 2 * k]), Square(d[i + 3 + 2 * k])));
            }
            i += 2 * nb + 4;
        }
        if (int(pos.size()) >= count) break;
    }
    // Already done (a task started again).
    std::set<int> done;
    {
        std::ifstream in(out_path);
        int fr, idx;
        for (std::string line; std::getline(in, line);)
            if (std::sscanf(line.c_str(), "%d %d", &fr, &idx) == 2 && fr == F) done.insert(idx);
    }
    std::printf("%zu positions with %d free squares, %zu already done, %d threads, timeout %.0f s, %s\n", pos.size(), F,
                done.size(), threads, timeout_s, exact ? "exact" : "win/draw/loss");
    std::fflush(stdout);
    std::mutex mu;
    std::atomic<size_t> next{0};
    auto worker = [&] {   // one position at a time per thread, its own solver (the application's options, the pass rule on: real games)
        EndgameSolver::Options o;
        o.tt_bits = tt_bits;
        o.regions = true;
        EndgameSolver solver(o);
        for (size_t i; (i = next++) < pos.size();) {
            if (done.count(int(i))) continue;
            std::atomic_bool stop{false}, finished{false};
            std::thread clock([&] {
                const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
                while (!finished && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(200));
                stop = true;
            });
            const auto t0 = std::chrono::steady_clock::now();
            const auto r = solver.solve(pos[i], !exact, &stop);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const bool solved = !stop.load();
            finished = true;
            clock.join();
            std::lock_guard lock(mu);
            if (FILE* f = std::fopen(out_path.c_str(), "a")) {
                std::fprintf(f, "%d %zu %d %d %llu %.0f\n", F, i, solved ? 1 : 0, r.value, (unsigned long long)r.nodes, ms);
                std::fclose(f);
            }
            std::printf("free %d  #%zu  %s  value %d  nodes %llu  %.1f s\n", F, i, solved ? "solved " : "TIMEOUT", r.value,
                        (unsigned long long)r.nodes, ms / 1000);
            std::fflush(stdout);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
}
