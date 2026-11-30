// split_study_main.cpp — can Black force the board to split early? (doc/solving.html: the
// weak solution needs the opening tree to narrow; in the dev's self-play the board stays
// one contested component down to ~30 free squares.)
//
//   ./split_study CFG [--games N] [--ms T] [--margin M] [--seed S] [--threads K] [--out FILE.csv]
//
// Players (both the dev player of CFG, one thread each, T ms per search):
//   dev       the dev's move;
//   shaper    among the moves whose value (a search of each child) is within M (in
//             expected-result units, value / WIN) of the best, the one that leaves the
//             fewest moves to the opponent (the proof's width), then the smallest largest
//             contested component;
//   connector the same, but the largest component and its own mobility as large as possible.
// Three pairings: dev vs dev (reference), shaper (Black) vs dev, shaper vs connector.
// Per game, until the split (two independent contested components or more): the number
// of free squares when it happens, White's mean number of legal moves before it, the
// dev's value for Black at that point; then both play the dev's moves to the end: the
// result. Random 2-ply openings (seed), the same for the three pairings. --out: one line per
// game (pairing, margin, ms, game, split_free, white_moves, value_at_split, result).
#include "minmax_nnue_dev_player.h"
#include "player.h"
#include "heuristic.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <atomic>
#include <string>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {
constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
uint64_t grow(uint64_t b) { const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H); return row | (row << 8) | (row >> 8); }

// The contested components: free regions (8-connected) linked through the pieces that
// touch several of them, keeping those touched by both sides. Returns (count, largest).
std::pair<int, int> contested(const Yolah& y) {
    const uint64_t free = y.free_squares();
    std::vector<uint64_t> reg;
    for (uint64_t left = free; left;) {
        uint64_t r = left & -left, prev = 0;
        while (r != prev) { prev = r; r = grow(r) & free; }
        reg.push_back(r);
        left &= ~r;
    }
    std::vector<int> par(reg.size());
    for (size_t a = 0; a < reg.size(); a++) par[a] = int(a);
    auto find = [&](int x) { while (par[x] != x) x = par[x] = par[par[x]]; return x; };
    for (uint64_t pb = y.bitboard(0) | y.bitboard(1); pb; pb &= pb - 1) {
        const uint64_t around = grow(pb & -pb);
        int first = -1;
        for (size_t a = 0; a < reg.size(); a++)
            if (reg[a] & around) { if (first < 0) first = int(a); else par[find(int(a))] = find(first); }
    }
    std::vector<uint64_t> comp(reg.size(), 0);
    for (size_t a = 0; a < reg.size(); a++) comp[find(int(a))] |= reg[a];
    int n = 0, big = 0;
    for (uint64_t c : comp) {
        if (!c) continue;
        const uint64_t t = grow(c);
        if ((t & y.bitboard(0)) && (t & y.bitboard(1))) { n++; big = std::max(big, std::popcount(c)); }
    }
    return {n, big};
}
int nb_moves(const Yolah& y, int side) {
    Yolah::MoveList ml;
    y.moves(uint8_t(side), ml);
    return ml.size() == 1 && ml[0] == Move::none() ? 0 : int(ml.size());
}

enum Kind { DEV, SHAPER, CONNECTOR };

// A player's move. dev: its own search. shaper / connector: every child searched, the
// near-best ones ranked by the shape they leave.
Move choose(MinMaxNNUE_DevPlayer& p, const Yolah& y, Kind kind, uint64_t us, double margin) {
    if (kind == DEV) return p.search(y, 64, us).move;
    const int me = y.current_player();
    Yolah::MoveList ml;
    y.moves(ml);
    if (ml.size() == 1) return ml[0];
    struct C { Move m; double v; int big, mob_opp, mob_me; };
    std::vector<C> cs;
    double best = -1e9;
    for (Move m : ml) {
        Yolah c = y;
        c.play(m);
        if (c.game_over()) { cs.push_back({m, 0, 0, 0, 0}); continue; }
        const auto r = p.search(c, 64, us);
        double v = -double(r.value) / heuristic::MAX_VALUE;   // for me, in expected-result units (proven wins beyond ±1)
        v = std::clamp(v, -2.0, 2.0);
        const auto [n, big] = contested(c);
        cs.push_back({m, v, n >= 2 ? 0 : big, nb_moves(c, 1 - me), nb_moves(c, me)});
        best = std::max(best, v);
    }
    const C* pick = nullptr;
    for (const C& c : cs) {
        if (c.v < best - margin) continue;
        if (!pick) { pick = &c; continue; }
        if (kind == SHAPER ? std::make_pair(c.mob_opp, c.big) < std::make_pair(pick->mob_opp, pick->big)
                           : std::make_pair(-c.big, -c.mob_me) < std::make_pair(-pick->big, -pick->mob_me))
            pick = &c;
    }
    return pick->m;
}

struct GameOut { int split_free = -1; double white_mob = 0; double value_at_split = 0; int result = 0; };

GameOut play_game(MinMaxNNUE_DevPlayer& pb, MinMaxNNUE_DevPlayer& pw, Kind kb, Kind kw, uint64_t us, double margin, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Yolah y;
    for (int k = 0; k < 2; k++) {   // a random 2-ply opening
        Yolah::MoveList ml;
        y.moves(ml);
        y.play(ml[rng() % ml.size()]);
    }
    GameOut g;
    double mob_sum = 0;
    int mob_n = 0;
    bool split = false;
    while (!y.game_over()) {
        const int side = y.current_player();
        if (!split) {
            const auto [n, big] = contested(y);
            if (n >= 2) {
                split = true;
                g.split_free = std::popcount(y.free_squares());
                const auto r = pb.search(y, 64, us);
                const double v = std::clamp(double(r.value) / heuristic::MAX_VALUE, -2.0, 2.0);
                g.value_at_split = side == Yolah::BLACK ? v : -v;
            }
            if (side == Yolah::WHITE) { mob_sum += nb_moves(y, Yolah::WHITE); mob_n++; }
        }
        Yolah::MoveList ml;
        y.moves(ml);
        Move m;
        if (ml.size() == 1) m = ml[0];
        else if (split) m = (side == Yolah::BLACK ? pb : pw).search(y, 64, us).move;   // after the split: plain dev play
        else m = choose(side == Yolah::BLACK ? pb : pw, y, side == Yolah::BLACK ? kb : kw, us, margin);
        y.play(m);
    }
    g.white_mob = mob_n ? mob_sum / mob_n : 0;
    const auto [b, w] = y.score();
    g.result = (b > w) - (b < w);
    if (!split) g.split_free = 0;
    return g;
}
}   // namespace

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    if (argc < 2) { std::fprintf(stderr, "usage: split_study CFG [--games N] [--ms T] [--margin M] [--seed S] [--threads K]\n"); return 1; }
    int games = 8, threads = 4;
    double ms = 30, margin = 0.05;
    uint64_t seed = 1;
    std::string out_path;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--games")) games = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--ms")) ms = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--margin")) margin = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::stoull(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--out")) out_path = argv[i + 1];
    }
    json cfg = json::parse(std::ifstream(argv[1]));
    cfg["nb threads"] = 1;
    cfg["tt size"] = 64;
    const uint64_t us = uint64_t(ms * 1000);
    struct Pairing { const char* name; Kind b, w; };
    const Pairing pairings[] = {{"dev vs dev", DEV, DEV}, {"shaper vs dev", SHAPER, DEV}, {"shaper vs connector", SHAPER, CONNECTOR}};
    for (const Pairing& pr : pairings) {
        std::vector<GameOut> out(games);
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++)
            pool.emplace_back([&] {
                auto b = Player::create(cfg), w = Player::create(cfg);
                auto* pb = dynamic_cast<MinMaxNNUE_DevPlayer*>(b.get());
                auto* pw = dynamic_cast<MinMaxNNUE_DevPlayer*>(w.get());
                for (int g; (g = next++) < games;) out[g] = play_game(*pb, *pw, pr.b, pr.w, us, margin, seed + g);
            });
        for (auto& t : pool) t.join();
        double sf = 0, mob = 0, val = 0;
        int wins = 0, draws = 0, losses = 0, never = 0;
        std::vector<int> splits;
        for (auto& g : out) {
            sf += g.split_free; mob += g.white_mob; val += g.value_at_split;
            if (g.split_free == 0) never++;
            splits.push_back(g.split_free);
            (g.result > 0 ? wins : g.result < 0 ? losses : draws)++;
        }
        std::sort(splits.begin(), splits.end());
        if (!out_path.empty())
            if (FILE* f = std::fopen(out_path.c_str(), "a")) {
                for (int g = 0; g < games; g++)
                    std::fprintf(f, "%s,%.2f,%.0f,%d,%d,%.2f,%.3f,%d\n", pr.name, margin, ms, g, out[g].split_free, out[g].white_mob, out[g].value_at_split, out[g].result);
                std::fclose(f);
            }
        std::printf("%-22s split at %.1f free (median %d, max %d, never %d) | White's moves before it %.1f | Black's value at the split %+.2f | Black %d W %d D %d L\n",
                    pr.name, sf / games, splits[games / 2], splits.back(), never, mob / games, val / games, wins, draws, losses);
        std::fflush(stdout);
    }
}
