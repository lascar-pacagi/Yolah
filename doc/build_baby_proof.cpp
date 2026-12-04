// build_baby_proof.cpp — the data of the proof-tree explorer of doc/solving.html (section 2.8):
// a real Baby Yolah endgame, Black to move and winning, and its smallest proof tree (one
// winning move at Black's nodes, every reply at White's), found by a plain minimax with the
// "blocked first" rule; plus the numbers of the start's two-ply tree.
//
//   g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc doc/build_baby_proof.cpp doc/final_baby.cpp \
//       doc/final_retro.cpp game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -o /tmp/bbp
//   /tmp/bbp [seed] > data.json    (then pasted between the BABY-PROOF markers of solving.html)
#include "final_baby.h"
#include "magic.h"
#include "zobrist.h"
#include <bit>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {
std::string sqname(int s) { return {char('a' + s % 8), char('1' + s / 8)}; }

bool blocked(const Yolah& y, int side) {
    Yolah::MoveList ml;
    y.moves(uint8_t(side), ml);
    return ml.size() == 1 && ml[0] == Move::none();
}
// The "blocked first" value for the side to move (no passes: the first block ends it).
int value(const Yolah& y, uint64_t& nodes) {
    ++nodes;
    const int me = y.current_player();
    if (blocked(y, me)) return me == Yolah::WHITE ? -1 : (blocked(y, Yolah::WHITE) ? 0 : -1);
    Yolah::MoveList ml;
    y.moves(ml);
    int best = -2;
    for (Move m : ml) {
        Yolah c = y;
        c.play(m);
        best = std::max(best, -value(c, nodes));
        if (best == 1) break;
    }
    return best;
}
uint64_t full_tree(const Yolah& y) {   // every position of the game tree, to the first block
    if (blocked(y, y.current_player())) return 1;
    Yolah::MoveList ml;
    y.moves(ml);
    uint64_t n = 1;
    for (Move m : ml) { Yolah c = y; c.play(m); n += full_tree(c); }
    return n;
}
// The smallest proof that Black wins from y (Black wins there): its size.
int proof_size(const Yolah& y) {
    if (blocked(y, y.current_player())) return 1;
    Yolah::MoveList ml;
    y.moves(ml);
    uint64_t nodes = 0;
    if (y.current_player() == Yolah::BLACK) {
        int best = 1 << 30;
        for (Move m : ml) {
            Yolah c = y; c.play(m);
            if (-value(c, nodes) == 1) best = std::min(best, proof_size(c));
        }
        return 1 + best;
    }
    int n = 1;
    for (Move m : ml) { Yolah c = y; c.play(m); n += proof_size(c); }
    return n;
}

// The start's 4 symmetries (identity, half turn, the two diagonal reflections).
uint64_t half_turn(uint64_t b) { uint64_t r = 0; for (; b; b &= b - 1) r |= uint64_t(1) << (63 - std::countr_zero(b)); return r; }
uint64_t diagonal(uint64_t b) { uint64_t r = 0; for (; b; b &= b - 1) { const int q = std::countr_zero(b); r |= uint64_t(1) << ((q % 8) * 8 + q / 8); } return r; }
uint64_t sym(uint64_t b, int k) { return k == 0 ? b : k == 1 ? half_turn(b) : k == 2 ? diagonal(b) : half_turn(diagonal(b)); }
// The number of classes of the positions after Black's first move.
int black_classes() {
    std::map<std::tuple<uint64_t, uint64_t, uint64_t>, int> seen;
    const Yolah s = final_baby::start_position();
    Yolah::MoveList ml;
    s.moves(ml);
    for (Move m : ml) {
        Yolah c = s;
        c.play(m);
        std::tuple<uint64_t, uint64_t, uint64_t> best{~0ULL, ~0ULL, ~0ULL};
        for (int k = 0; k < 4; k++)
            best = std::min(best, std::make_tuple(sym(c.bitboard(Yolah::BLACK), k), sym(c.bitboard(Yolah::WHITE), k), sym(c.empty_bitboard(), k)));
        seen[best]++;
    }
    return int(seen.size());
}

std::string board(const Yolah& y) {   // the inner 6×6, rank 7 first: B W # .
    std::string s = "[";
    for (int r = 6; r >= 1; r--) {
        s += "\"";
        for (int f = 1; f <= 6; f++) {
            const uint64_t b = uint64_t(1) << (r * 8 + f);
            s += (y.bitboard(Yolah::BLACK) & b) ? 'B' : (y.bitboard(Yolah::WHITE) & b) ? 'W' : (y.empty_bitboard() & b) ? '#' : '.';
        }
        s += r > 1 ? "\"," : "\"";
    }
    return s + "]";
}
int counter = 0;
std::string out;
// Writes the proof tree's nodes; returns the node's id.
int emit(const Yolah& y, const std::string& move) {
    const int id = counter++;
    std::string kids;
    const int me = y.current_player();
    std::string kind, note;
    if (blocked(y, me)) {
        kind = "leaf";
        note = me == Yolah::WHITE ? "White is blocked first: Black wins" : "Black is blocked";
    } else {
        Yolah::MoveList ml;
        y.moves(ml);
        uint64_t nodes = 0;
        if (me == Yolah::BLACK) {
            kind = "or";
            Move pick = Move::none();
            int best = 1 << 30, winning = 0;
            for (Move m : ml) {
                Yolah c = y; c.play(m);
                if (-value(c, nodes) == 1) { winning++; const int sz = proof_size(c); if (sz < best) { best = sz; pick = m; } }
            }
            note = std::to_string(ml.size()) + " moves, " + std::to_string(winning) + " winning; the proof keeps one";
            Yolah c = y; c.play(pick);
            kids = std::to_string(emit(c, sqname(pick.from_sq()) + "-" + sqname(pick.to_sq())));
        } else {
            kind = "and";
            note = ml.size() == 1 ? std::string("1 reply") : std::to_string(ml.size()) + " replies: the proof answers each";
            for (Move m : ml) {
                Yolah c = y; c.play(m);
                const int k = emit(c, sqname(m.from_sq()) + "-" + sqname(m.to_sq()));
                kids += (kids.empty() ? "" : ",") + std::to_string(k);
            }
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof buf, "{\"id\":%d,\"move\":\"%s\",\"kind\":\"%s\",\"note\":\"%s\",\"free\":%d,\"board\":", id, move.c_str(), kind.c_str(),
                  note.c_str(), std::popcount(y.free_squares()));
    out += std::string(out.empty() ? "" : ",\n") + buf + board(y) + ",\"kids\":[" + kids + "]}";
    return id;
}
}   // namespace

int main(int argc, char** argv) {
    magic::init();
    zobrist::init();
    std::mt19937_64 rng(argc > 1 ? std::atoll(argv[1]) : 7);
    // a random Baby Yolah game to 8 free squares (28 at the start, one fewer per move: Black to move), a Black win whose proof
    // tree has 14 to 24 nodes, where most of Black's first moves lose and at least two White
    // nodes of the proof have several replies
    for (int tries = 0; tries < 200000; tries++) {
        Yolah y = final_baby::start_position();
        bool ok = true;
        while (std::popcount(y.free_squares()) > 8) {
            Yolah::MoveList ml;
            y.moves(ml);
            if (ml.size() == 1 && ml[0] == Move::none()) { ok = false; break; }
            y.play(ml[rng() % ml.size()]);
        }
        if (!ok || y.current_player() != Yolah::BLACK || blocked(y, Yolah::BLACK)) continue;
        uint64_t nodes = 0;
        if (value(y, nodes) != 1) continue;
        Yolah::MoveList ml;
        y.moves(ml);
        if (ml.size() < 5) continue;
        // an instructive one: some of Black's first moves lose, and White's nodes in the
        // proof have several replies
        int winning = 0;
        for (Move m : ml) { Yolah c = y; c.play(m); uint64_t k = 0; winning += -value(c, k) == 1; }
        if (winning > int(ml.size()) / 2) continue;
        const int ps = proof_size(y);
        if (ps < 14 || ps > 24) continue;
        counter = 0; out.clear();
        emit(y, "");
        int wide = 0;   // White nodes with 2 replies or more
        for (size_t p = out.find("\"and\""); p != std::string::npos; p = out.find("\"and\"", p + 1))
            wide += out.compare(out.find("\"note\":\"", p) + 8, 2, "1 ") != 0;
        if (wide < 2) continue;
        uint64_t mm = 0;
        value(y, mm);
        // the tree's top: Black's first moves by class under the start's 4 symmetries
        const final_baby::Tree t = final_baby::build_tree();
        std::printf("{\"root\":0,\"proof\":%d,\"full\":%llu,\"minimax\":%llu,\"start\":{\"black\":%zu,\"black_classes\":%d,\"leaves\":%d,\"tasks\":%zu},\"nodes\":[\n%s]}\n",
                    ps, (unsigned long long)full_tree(y), (unsigned long long)mm, t.black.size(), black_classes(), 1212, t.tasks.size(), out.c_str());
        return 0;
    }
    return 1;
}
