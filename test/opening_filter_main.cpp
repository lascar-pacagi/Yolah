// opening_filter_main.cpp — the user's idea for the weak solution (doc/solving.html): in the
// opening, the prover could restrict its moves with simple structural filters. Does a
// player restricted that way for its first K moves keep its result against the same
// player unrestricted? And how many of the moves does each filter keep (the prover's
// width in a proof search)?
//
//   ./opening_filter CFG --filter F --k K [--games N] [--ms T] [--threads P] [--seed S] [--out FILE.csv]
//
// The filters, on the landing square, in the position after the move (F: letters combined):
//   A  keep the moves landing on the line of an enemy piece (a square an enemy piece
//      reaches in a straight line, nothing in between);
//   B  drop the moves landing next to one of our other pieces;
//   C  drop the moves landing on the line of one of our other pieces;
//   (none of the moves passes: all of them are kept).
// Both players are the dev player of CFG (one thread). During its first K moves each
// chooses by a search of T ms of every candidate move (the filtered one among the moves
// that pass, the other among all): the same way of choosing, only the filter differs.
// After that, both play the dev's own moves (T ms). Each random 2-ply opening is played
// twice, the filtered player Black then White. --out: one line per game (filter, k, ms,
// game, filtered side, result for the filtered player, share of the moves kept).
#include "minmax_nnue_dev_player.h"
#include "player.h"
#include "heuristic.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
uint64_t grow(uint64_t b) { const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H); return row | (row << 8) | (row >> 8); }

// Does move m of `me` pass the filter?
bool passes(const Yolah& y, Move m, int me, const std::string& f) {
    const uint64_t to = uint64_t(1) << m.to_sq();
    Yolah c = y;
    c.play(m);
    const uint64_t occ = c.occupied_squares();
    const uint64_t mine_others = c.bitboard(me) & ~to, his = c.bitboard(1 - me);
    auto on_line_of = [&](uint64_t pieces) {
        for (uint64_t b = pieces; b; b &= b - 1)
            if (attacks_bb(Square(std::countr_zero(b)), occ) & to) return true;
        return false;
    };
    if (f.find('A') != std::string::npos && !on_line_of(his)) return false;
    if (f.find('B') != std::string::npos && (grow(mine_others) & to)) return false;
    if (f.find('C') != std::string::npos && on_line_of(mine_others)) return false;
    return true;
}

// The best of the candidate moves by a search of each child (value for the mover).
Move best_of(MinMaxNNUE_DevPlayer& p, const Yolah& y, const std::vector<Move>& cand, uint64_t us) {
    Move best = cand[0];
    double bv = -1e9;
    for (Move m : cand) {
        Yolah c = y;
        c.play(m);
        double v;
        if (c.game_over()) {
            const auto [b, w] = c.score();
            const int d = (y.current_player() == Yolah::BLACK ? 1 : -1) * (int(b) - int(w));
            v = d > 0 ? 3 : d < 0 ? -3 : 0;
        } else {
            v = -double(p.search(c, 64, us).value) / heuristic::MAX_VALUE;
        }
        if (v > bv) { bv = v; best = m; }
    }
    return best;
}

struct Out { int result = 0; double kept = 0; int counted = 0; };

// One game: the filtered player plays `fside`. Result for the filtered player.
Out play(MinMaxNNUE_DevPlayer& pf, MinMaxNNUE_DevPlayer& pu, int fside, const std::string& f, int k, uint64_t us, uint64_t seed) {
    std::mt19937_64 rng(seed);
    Yolah y;
    for (int i = 0; i < 2; i++) {
        Yolah::MoveList ml;
        y.moves(ml);
        y.play(ml[rng() % ml.size()]);
    }
    Out o;
    double kept_sum = 0;
    int moves_done[2] = {0, 0};
    while (!y.game_over()) {
        const int side = y.current_player();
        MinMaxNNUE_DevPlayer& p = side == fside ? pf : pu;
        Yolah::MoveList ml;
        y.moves(ml);
        Move m;
        if (ml.size() == 1) m = ml[0];
        else if (moves_done[side] < k) {   // the opening: the same way of choosing for both, the filter for one
            std::vector<Move> cand;
            if (side == fside) {
                for (Move x : ml) if (passes(y, x, side, f)) cand.push_back(x);
                kept_sum += double(cand.size()) / ml.size();
                o.counted++;
                if (cand.empty()) cand.assign(ml.begin(), ml.end());
            } else {
                cand.assign(ml.begin(), ml.end());
            }
            m = best_of(p, y, cand, us);
        } else {
            m = p.search(y, 64, us).move;
        }
        if (m != Move::none()) moves_done[side]++;
        y.play(m);
    }
    const auto [b, w] = y.score();
    const int d = (fside == Yolah::BLACK ? 1 : -1) * (int(b) - int(w));
    o.result = (d > 0) - (d < 0);
    o.kept = o.counted ? kept_sum / o.counted : 1;
    return o;
}
}   // namespace

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    if (argc < 2) { std::fprintf(stderr, "usage: opening_filter CFG --filter F --k K [--games N] [--ms T] [--threads P] [--seed S] [--out FILE.csv]\n"); return 1; }
    std::string f = "A", out_path;
    int k = 4, games = 8, threads = 4;
    double ms = 30;
    uint64_t seed = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--filter")) f = argv[i + 1];
        else if (!std::strcmp(argv[i], "--k")) k = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--games")) games = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--ms")) ms = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::stoull(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--out")) out_path = argv[i + 1];
    }
    json cfg = json::parse(std::ifstream(argv[1]));
    cfg["nb threads"] = 1;
    cfg["tt size"] = 64;
    const uint64_t us = uint64_t(ms * 1000);
    std::vector<Out> res(2 * games);
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&] {
            auto a = Player::create(cfg), b = Player::create(cfg);
            auto* pf = dynamic_cast<MinMaxNNUE_DevPlayer*>(a.get());
            auto* pu = dynamic_cast<MinMaxNNUE_DevPlayer*>(b.get());
            for (int i; (i = next++) < 2 * games;)
                res[i] = play(*pf, *pu, i % 2 == 0 ? Yolah::BLACK : Yolah::WHITE, f, k, us, seed + i / 2);
        });
    for (auto& t : pool) t.join();
    int w = 0, d = 0, l = 0;
    double kept = 0;
    for (auto& o : res) { (o.result > 0 ? w : o.result < 0 ? l : d)++; kept += o.kept; }
    const double score = (w + 0.5 * d) / res.size();
    std::printf("filter %s, k %d: %zu games, filtered player %d W %d D %d L, score %.3f, moves kept %.0f %%\n",
                f.c_str(), k, res.size(), w, d, l, score, 100 * kept / res.size());
    if (!out_path.empty())
        if (FILE* fo = std::fopen(out_path.c_str(), "a")) {
            for (size_t i = 0; i < res.size(); i++)
                std::fprintf(fo, "%s,%d,%.0f,%zu,%s,%d,%.3f\n", f.c_str(), k, ms, i / 2, i % 2 == 0 ? "black" : "white", res[i].result, res[i].kept);
            std::fclose(fo);
        }
}
