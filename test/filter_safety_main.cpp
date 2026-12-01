// filter_safety_main.cpp — are the opening filters safe for a proof? (doc/solving.html)
// An exact test, without the noise of matches: on positions of real games solved by the
// normal-play solver (player/normal_play_solver.h), when the side to move can win or hold
// the draw, does the filter keep at least one move that keeps that result?
//
//   ./filter_safety GAMES_DIR FREE COUNT FILTER [FILTER ...]
//
// For each filter (test/opening_filters.h; "+" is ignored here: it needs a search), over the
// positions whose side to move does not lose: the share where a kept move keeps the result,
// the share of the moves kept, and the same safety for a random subset of the same size
// (1 − C(n − p, k) / C(n, k), p the moves that keep the result): a filter is worth more than
// chance only above it. The positions are real game positions before any pass.
#include "normal_play_solver.h"
#include "opening_filters.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    if (argc < 5) { std::fprintf(stderr, "usage: filter_safety GAMES_DIR FREE COUNT FILTER [FILTER ...]\n"); return 1; }
    const int F = std::atoi(argv[2]), N = std::atoi(argv[3]);
    std::vector<std::string> filters(argv + 4, argv + argc);
    std::vector<std::string> files;
    for (auto& e : fs::directory_iterator(argv[1])) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::mt19937_64 rng(7);
    std::shuffle(files.begin(), files.end(), rng);
    std::vector<Yolah> pos;
    for (auto& path : files) {
        std::ifstream in(path, std::ios::binary);
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (size_t i = 0; i + 1 < d.size() && int(pos.size()) < N;) {
            const int nb = d[i];
            if (i + 2 * nb + 4 > d.size()) break;
            Yolah y;
            bool passed = false;
            for (int k = 0; k < nb && !y.game_over(); k++) {
                const Move m(Square(d[i + 2 + 2 * k]), Square(d[i + 3 + 2 * k]));
                if (std::popcount(y.free_squares()) == F) {
                    if (!passed) pos.push_back(y);
                    break;
                }
                if (m == Move::none()) passed = true;
                y.play(m);
            }
            i += 2 * nb + 4;
        }
        if (int(pos.size()) >= N) break;
    }
    NormalPlaySolver::Options o;
    NormalPlaySolver solver(o);
    // per position: its value, the moves that keep it
    struct P { Yolah y; int v; std::vector<Move> good; int n; };
    std::vector<P> ps;
    int lost = 0;
    for (const Yolah& y : pos) {
        const int v = solver.solve(y);
        if (v < 0) { lost++; continue; }   // lost: every move is as good, nothing to test
        Yolah::MoveList ml;
        y.moves(ml);
        if (ml.size() == 1) continue;      // one move (or a pass): no choice
        P p{y, v, {}, int(ml.size())};
        for (Move m : ml) {
            Yolah c = y;
            c.play(m);
            if (-solver.solve(c) >= v) p.good.push_back(m);
        }
        ps.push_back(p);
    }
    std::printf("%zu positions at %d free squares: %zu where the side to move does not lose (%d lost), "
                "moves per position %.1f, of which keep the result %.1f\n", pos.size(), F, ps.size(), lost,
                ps.empty() ? 0.0 : [&] { double s = 0; for (auto& p : ps) s += p.n; return s / ps.size(); }(),
                ps.empty() ? 0.0 : [&] { double s = 0; for (auto& p : ps) s += p.good.size(); return s / ps.size(); }());
    std::printf("%-8s %8s %8s %14s\n", "filter", "safe", "kept", "random, same size");
    for (const std::string& f : filters) {
        double safe = 0, kept = 0, chance = 0;
        for (auto& p : ps) {
            const auto k = opening_filters::filter_moves(p.y, f);
            bool ok = false;
            for (Move m : k) ok = ok || std::find(p.good.begin(), p.good.end(), m) != p.good.end();
            safe += ok;
            kept += double(k.size()) / p.n;
            // chance that a random subset of the same size holds a good move
            const int n = p.n, g = int(p.good.size()), ks = int(k.size());
            double none = 1;   // C(n − g, ks) / C(n, ks)
            for (int i = 0; i < ks; i++) none *= double(n - g - i) / double(n - i);
            if (ks > n - g) none = 0;
            chance += 1 - std::max(0.0, none);
        }
        const double c = ps.empty() ? 1 : ps.size();
        std::printf("%-8s %7.1f%% %7.1f%% %13.1f%%\n", f.c_str(), 100 * safe / c, 100 * kept / c, 100 * chance / c);
    }
}
