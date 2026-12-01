#ifndef OPENING_FILTERS_H
#define OPENING_FILTERS_H
// opening_filters.h — the opening move filters of the weak-solving study (doc/solving.html;
// test/opening_filter_main.cpp, test/filter_safety_main.cpp). A filter is a string of letters;
// every letter must pass (the landing square, in the position after the move):
//   A  the move takes at least one move away from the opponent (equivalently: it lands on
//      the line of an enemy piece; the start square was occupied already, so the landing
//      square is the only free square that disappears)
//   G  it takes at least 2 moves away from the opponent;   H  at least 3
//   D  it lands on the lines of at least two enemy pieces
//   B  not next to one of our other pieces;   E  not within two squares (king distance) of one
//   C  not on the line of one of our other pieces (C implies B: a neighbour is on a line)
//   F  not on the line of one of our other pieces at most two squares away
//   W  its start or landing square touches a hole (walls of holes)
// Ranking letters, after the others: among the moves left, keep the better half by
//   N  (opponent's moves taken away) − 0.5 × (moves taken away from our other pieces)
//   M  the same with 1 × instead of 0.5
// "+": the caller adds the best excluded move (a short search; opening_filter only).
// No move left: all of them (a filter never leaves a player without a move).
#include "game.h"
#include "magic.h"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <string>
#include <vector>

namespace opening_filters {

inline uint64_t grow(uint64_t b) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}
// The legal moves of `side` in y, without the moves of the piece on `skip` (−1: none).
inline int count_moves(const Yolah& y, int side, int skip = -1) {
    Yolah::MoveList ml;
    y.moves(uint8_t(side), ml);
    int n = 0;
    for (Move m : ml)
        if (m != Move::none() && int(m.from_sq()) != skip) n++;
    return n;
}

struct Info { Move m; bool pass; double net_half, net_one; };

// The moves of the side to move of y that the filter keeps (all of them if none passes).
inline std::vector<Move> filter_moves(const Yolah& y, const std::string& f, std::vector<Move>* excluded = nullptr) {
    const int me = y.current_player(), opp = 1 - me;
    Yolah::MoveList ml;
    y.moves(ml);
    std::vector<Move> all(ml.begin(), ml.end());
    if (all.size() == 1 && all[0] == Move::none()) return all;
    auto has = [&](char c) { return f.find(c) != std::string::npos; };
    const int opp_before = count_moves(y, opp);
    std::vector<Info> info;
    for (Move m : all) {
        Yolah c = y;
        c.play(m);
        const uint64_t to = uint64_t(1) << m.to_sq();
        const uint64_t occ = c.occupied_squares();
        const uint64_t mine_others = c.bitboard(me) & ~to, his = c.bitboard(opp);
        auto lines_of = [&](uint64_t pieces, int max_dist) {
            int n = 0;
            for (uint64_t b = pieces; b; b &= b - 1) {
                const int sq = std::countr_zero(b);
                if (!(attacks_bb(Square(sq), occ) & to)) continue;
                const int dist = std::max(std::abs(sq % 8 - int(m.to_sq()) % 8), std::abs(sq / 8 - int(m.to_sq()) / 8));
                if (dist <= max_dist) n++;
            }
            return n;
        };
        const int taken_opp = opp_before - count_moves(c, opp);
        const int taken_own = count_moves(y, me, int(m.from_sq())) - count_moves(c, me, int(m.to_sq()));
        bool ok = true;
        if (has('A') && taken_opp < 1) ok = false;
        if (has('G') && taken_opp < 2) ok = false;
        if (has('H') && taken_opp < 3) ok = false;
        if (has('D') && lines_of(his, 8) < 2) ok = false;
        if (has('B') && (grow(mine_others) & to)) ok = false;
        if (has('E') && (grow(grow(mine_others)) & to)) ok = false;
        if (has('C') && lines_of(mine_others, 8) > 0) ok = false;
        if (has('F') && lines_of(mine_others, 2) > 0) ok = false;
        if (has('W') && !((grow(uint64_t(1) << m.from_sq()) | grow(to)) & y.empty_bitboard())) ok = false;
        info.push_back({m, ok, taken_opp - 0.5 * taken_own, double(taken_opp - taken_own)});
    }
    std::vector<Info> kept;
    for (auto& i : info) if (i.pass) kept.push_back(i);
    if ((has('N') || has('M')) && kept.size() > 1) {   // the better half by the net score
        const bool one = has('M');
        std::sort(kept.begin(), kept.end(), [&](const Info& a, const Info& b) { return (one ? a.net_one : a.net_half) > (one ? b.net_one : b.net_half); });
        kept.resize((kept.size() + 1) / 2);
    }
    if (kept.empty()) { if (excluded) excluded->clear(); return all; }
    std::vector<Move> out;
    for (auto& i : kept) out.push_back(i.m);
    if (excluded) {
        excluded->clear();
        for (Move m : all)
            if (std::find(out.begin(), out.end(), m) == out.end()) excluded->push_back(m);
    }
    return out;
}

}   // namespace opening_filters

#endif
