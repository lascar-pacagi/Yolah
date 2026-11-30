// normal_play_check — the normal-play solver (player/normal_play_solver.h) against the
// exact endgame solver's win / draw / loss search with the pass rule, on positions of
// real games (data/games): the same results, and their nodes and times.
//   normal_play_check GAMES_DIR FREE COUNT
#include "endgame_solver.h"
#include "normal_play_solver.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    if (argc < 4) { std::fprintf(stderr, "usage: normal_play_check GAMES_DIR FREE COUNT\n"); return 1; }
    const int F = std::atoi(argv[2]), N = std::atoi(argv[3]);
    std::vector<std::string> files;
    for (auto& e : fs::directory_iterator(argv[1])) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    std::mt19937_64 rng(5);
    std::shuffle(files.begin(), files.end(), rng);
    std::vector<Yolah> pos;
    for (auto& path : files) {
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (size_t i = 0; i + 1 < d.size() && int(pos.size()) < N;) {
            const int nb = d[i];
            if (i + 2 * nb + 4 > d.size()) break;
            Yolah y;
            bool passed = false;
            for (int k = 0; k < nb && !y.game_over(); k++) {
                const Move m(Square(d[i + 2 + 2 * k]), Square(d[i + 3 + 2 * k]));
                if (std::popcount(y.free_squares()) == F && !passed) {
                    const auto [b, w] = y.score();
                    const uint16_t mn = std::min(b, w);
                    Yolah p = y;
                    p.set_state(y.bitboard(0), y.bitboard(1), y.empty_bitboard(), b - mn, w - mn, y.nb_plies());
                    // a real game position before any pass: Black's score − White's = 0 or 1 (the side to move)
                    if (int(b) - int(w) == int(y.nb_plies() & 1)) pos.push_back(p);
                    break;
                }
                if (m == Move::none()) passed = true;
                y.play(m);
            }
            i += 2 * nb + 4;
        }
        if (int(pos.size()) >= N) break;
    }
    // the bitboard symmetries against a square-by-square reference
    std::printf("%zu positions at %d free squares\n", pos.size(), F);
    // reference
    EndgameSolver::Options eo;
    eo.tt_bits = 22;
    eo.regions = true;
    EndgameSolver ref(eo);
    std::vector<int> truth;
    uint64_t ref_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (auto& p : pos) {
        auto r = ref.solve(p, true);
        ref_nodes += r.nodes;
        truth.push_back((r.value > 0) - (r.value < 0));
    }
    double ref_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("EndgameSolver (WLD, regions): nodes %llu, %.2f s\n", (unsigned long long)ref_nodes, ref_s);
    struct V { const char* name; bool credit, canonical; };
    for (V v : {V{"normal play", false, false}, V{"+ credit", true, false}, V{"+ credit + canonical", true, true}}) {
        NormalPlaySolver::Options o;
        o.credit = v.credit;
        o.canonical = v.canonical;
        NormalPlaySolver s(o);
        int bad = 0;
        t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < pos.size(); i++)
            if (s.solve(pos[i]) != truth[i]) bad++;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%-22s nodes %12llu  %.2f s  mismatches %d\n", v.name, (unsigned long long)s.nodes, sec, bad);
    }
}
