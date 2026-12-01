// opening_filter_main.cpp — the user's idea for the weak solution (doc/solving.html): in the
// opening, the prover could restrict its moves with simple structural filters. Does a
// player restricted that way for its first K moves keep its result against the same
// player unrestricted? And how many of the moves does each filter keep (the prover's
// width in a proof search)?
//
//   ./opening_filter CFG --filter F --k K [--games N] [--ms T] [--threads P] [--seed S] [--out FILE.csv] [--replies 1]
//
// The filters, on the landing square, in the position after the move (F: letters combined):
//   A  keep the moves landing on the line of an enemy piece (a square an enemy piece
//      reaches in a straight line, nothing in between);
//   B  drop the moves landing next to one of our other pieces;
//   C  drop the moves landing on the line of one of our other pieces;
//   D  keep the moves landing on the lines of at least two enemy pieces (cuts two rays at once);
//   E  drop the moves landing within two squares (king distance) of one of our other pieces;
//   F  drop the moves landing on the line of one of our other pieces at most two squares away;
//   W  keep the moves whose start or landing square touches a hole (walls of holes);
//   (none of the moves passes: all of them are kept).
// --replies 1 (a slice of a proof): the filtered player is Black; its first move is the
// dev's move at depth 9 from the initial position (always the same), then game g starts with White's g-th
// legal reply (all of them, once each): how many replies does filtered Black hold?
// Measured besides the result (Gemini's point: in a proof for Black, the size comes from
// White's moves): during the filtered opening, the mean of log(number of the opponent's
// legal moves) at its turns, and the free squares when the board first splits into two
// contested components (0: never).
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
#include <cmath>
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
    auto lines_of = [&](uint64_t pieces, int max_dist) {   // how many of the pieces reach `to` in a straight line
        int n = 0;
        for (uint64_t b = pieces; b; b &= b - 1) {
            const int sq = std::countr_zero(b);
            if (!(attacks_bb(Square(sq), occ) & to)) continue;
            const int dist = std::max(std::abs(sq % 8 - int(m.to_sq()) % 8), std::abs(sq / 8 - int(m.to_sq()) / 8));
            if (dist <= max_dist) n++;
        }
        return n;
    };
    auto has = [&](char c) { return f.find(c) != std::string::npos; };
    if (has('A') && lines_of(his, 8) < 1) return false;
    if (has('D') && lines_of(his, 8) < 2) return false;
    if (has('B') && (grow(mine_others) & to)) return false;
    if (has('E') && (grow(grow(mine_others)) & to)) return false;
    if (has('C') && lines_of(mine_others, 8) > 0) return false;
    if (has('F') && lines_of(mine_others, 2) > 0) return false;
    if (has('W') && !((grow(uint64_t(1) << m.from_sq()) | grow(to)) & y.empty_bitboard())) return false;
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

// The contested components (as in split_study): how many.
int contested_count(const Yolah& y) {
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
    int n = 0;
    for (uint64_t c : comp) {
        if (!c) continue;
        const uint64_t t = grow(c);
        if ((t & y.bitboard(0)) && (t & y.bitboard(1))) n++;
    }
    return n;
}

struct Out { int result = 0; double kept = 0; int counted = 0; double log_opp = 0; int split_free = 0; };

// One game: the filtered player plays `fside`. Result for the filtered player.
// start: the position to play from (a random 2-ply opening, or a slice of the proof).
Out play(MinMaxNNUE_DevPlayer& pf, MinMaxNNUE_DevPlayer& pu, int fside, const std::string& f, int k, uint64_t us, Yolah y,
         int moves_done_f) {
    Out o;
    double kept_sum = 0, log_sum = 0;
    int log_n = 0;
    int moves_done[2] = {0, 0};
    moves_done[fside] = moves_done_f;
    while (!y.game_over()) {
        const int side = y.current_player();
        if (!o.split_free && contested_count(y) >= 2) o.split_free = std::popcount(y.free_squares());
        if (side != fside && moves_done[fside] < k) {   // the opponent's width while the filter is on
            Yolah::MoveList mo;
            y.moves(mo);
            if (!(mo.size() == 1 && mo[0] == Move::none())) { log_sum += std::log(double(mo.size())); log_n++; }
        }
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
    o.log_opp = log_n ? log_sum / log_n : 0;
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
    bool replies = false;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--filter")) f = argv[i + 1];
        else if (!std::strcmp(argv[i], "--k")) k = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--games")) games = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--ms")) ms = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::stoull(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--out")) out_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--replies")) replies = std::atoi(argv[i + 1]) != 0;
    }
    json cfg = json::parse(std::ifstream(argv[1]));
    cfg["nb threads"] = 1;
    cfg["tt size"] = 64;
    const uint64_t us = uint64_t(ms * 1000);
    // The starts: random 2-ply openings played twice (both colours), or the slice of a proof:
    // Black's unfiltered first move, then each of White's replies (filtered player Black).
    std::vector<Yolah> starts;
    std::vector<int> fsides, done_f;
    if (replies) {
        auto a = Player::create(cfg);
        auto* p = dynamic_cast<MinMaxNNUE_DevPlayer*>(a.get());
        Yolah y;
        Yolah::MoveList ml;
        y.moves(ml);
        y.play(p->search(y, 9, 0).move);   // a fixed depth, no clock: the same first move at every run
        Yolah::MoveList wl;
        y.moves(wl);
        for (Move w : wl) { Yolah c = y; c.play(w); starts.push_back(c); fsides.push_back(Yolah::BLACK); done_f.push_back(1); }
        games = int(starts.size());
    } else {
        for (int g = 0; g < games; g++) {
            std::mt19937_64 rng(seed + g);
            Yolah y;
            for (int i = 0; i < 2; i++) {
                Yolah::MoveList ml;
                y.moves(ml);
                y.play(ml[rng() % ml.size()]);
            }
            for (int side : {Yolah::BLACK, Yolah::WHITE}) { starts.push_back(y); fsides.push_back(side); done_f.push_back(0); }
        }
    }
    std::vector<Out> res(starts.size());
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&] {
            auto a = Player::create(cfg), b = Player::create(cfg);
            auto* pf = dynamic_cast<MinMaxNNUE_DevPlayer*>(a.get());
            auto* pu = dynamic_cast<MinMaxNNUE_DevPlayer*>(b.get());
            for (int i; (i = next++) < int(starts.size());)
                res[i] = play(*pf, *pu, fsides[i], f, k, us, starts[i], done_f[i]);
        });
    for (auto& t : pool) t.join();
    int w = 0, d = 0, l = 0;
    double kept = 0, lo = 0;
    for (auto& o : res) { (o.result > 0 ? w : o.result < 0 ? l : d)++; kept += o.kept; lo += o.log_opp; }
    const double score = (w + 0.5 * d) / res.size();
    std::printf("filter %s, k %d: %zu games, filtered player %d W %d D %d L, score %.3f, moves kept %.0f %%, opponent's moves (geometric mean) %.1f\n",
                f.c_str(), k, res.size(), w, d, l, score, 100 * kept / res.size(), std::exp(lo / res.size()));
    if (!out_path.empty())
        if (FILE* fo = std::fopen(out_path.c_str(), "a")) {
            for (size_t i = 0; i < res.size(); i++)
                std::fprintf(fo, "%s,%d,%.0f,%zu,%s,%d,%.3f,%.4f,%d,%d\n", f.c_str(), k, ms, replies ? i : i / 2,
                             fsides[i] == Yolah::BLACK ? "black" : "white", res[i].result, res[i].kept, res[i].log_opp, res[i].split_free, int(replies));
            std::fclose(fo);
        }
}
