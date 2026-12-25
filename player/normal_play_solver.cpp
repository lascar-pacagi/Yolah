#include "normal_play_solver.h"
#include "zobrist.h"
#include <algorithm>
#include <bit>

namespace {

constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
// The 8 neighbours of a set of squares (and the set itself).
inline uint64_t grow(uint64_t b) {
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}
// The free squares the pieces can still reach (a slide is a chain of king steps over free squares).
inline uint64_t reach(uint64_t pieces, uint64_t free) {
    uint64_t r = grow(pieces) & free, prev = 0;
    while (r != prev) { prev = r; r = grow(r) & free; }
    return r;
}
// The board's symmetries on bitboards (a1 = bit 0, square = rank · 8 + file).
inline uint64_t flip_v(uint64_t x) { return __builtin_bswap64(x); }   // rank r → 7 − r
inline uint64_t mirror_h(uint64_t x) {                                 // file f → 7 − f
    constexpr uint64_t k1 = 0x5555555555555555ULL, k2 = 0x3333333333333333ULL, k4 = 0x0f0f0f0f0f0f0f0fULL;
    x = ((x >> 1) & k1) | ((x & k1) << 1);
    x = ((x >> 2) & k2) | ((x & k2) << 2);
    return ((x >> 4) & k4) | ((x & k4) << 4);
}
inline uint64_t transpose(uint64_t x) {                                // (rank, file) → (file, rank)
    constexpr uint64_t k1 = 0x5500550055005500ULL, k2 = 0x3333000033330000ULL, k4 = 0x0f0f0f0f00000000ULL;
    uint64_t t = k4 & (x ^ (x << 28)); x ^= t ^ (t >> 28);
    t = k2 & (x ^ (x << 14)); x ^= t ^ (t >> 14);
    t = k1 & (x ^ (x << 7)); x ^= t ^ (t >> 7);
    return x;
}
// Transform t (0..7): transpose if bit 2, then mirror if bit 1, then flip if bit 0.
inline uint64_t sym(int t, uint64_t x) {
    if (t & 4) x = transpose(x);
    if (t & 2) x = mirror_h(x);
    if (t & 1) x = flip_v(x);
    return x;
}
// The inverse of sym(t): the same three steps in the reverse order (each is its own inverse).
inline uint64_t unsym(int t, uint64_t x) {
    if (t & 1) x = flip_v(x);
    if (t & 2) x = mirror_h(x);
    if (t & 4) x = transpose(x);
    return x;
}
// A move seen in the image by sym(t), and back.
inline Move to_image(int t, Move m) {
    return Move(Square(std::countr_zero(sym(t, uint64_t(1) << m.from_sq()))), Square(std::countr_zero(sym(t, uint64_t(1) << m.to_sq()))));
}
inline Move from_image(int t, int from, int to) {
    return Move(Square(std::countr_zero(unsym(t, uint64_t(1) << from))), Square(std::countr_zero(unsym(t, uint64_t(1) << to))));
}
inline uint64_t mix(uint64_t x) {   // splitmix64's finaliser
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}   // namespace

NormalPlaySolver::NormalPlaySolver(const Options& o) : opt(o) {
    table.assign(size_t(1) << opt.tt_bits, Entry{0, -2, 2, 0, 0, 0});
    mask = (table.size() - 1) & ~uint64_t(1);   // the bucket's first entry (an even index)
}

NormalPlaySolver::Entry* NormalPlaySolver::probe(uint64_t k) {
    Entry* b = &table[k & mask];
    return b[0].key == k ? &b[0] : b[1].key == k ? &b[1] : nullptr;
}

// Two entries per bucket (measured: always-replace in one slot cost ×1.6–2 nodes once the
// table holds hundreds of nodes per entry, as on the cluster): the position already there is
// updated in place; otherwise the first slot keeps the costlier of the old and the new
// (the one beaten moves to the second slot), the second slot takes the rest.
void NormalPlaySolver::store(uint64_t k, int lo, int hi, Move m, uint64_t work) {
    Entry* b = &table[k & mask];
    const Entry e{k, int8_t(lo), int8_t(hi), m == Move::none() ? uint8_t(0) : uint8_t(m.from_sq()),
                  m == Move::none() ? uint8_t(0) : uint8_t(m.to_sq()), uint32_t(std::min<uint64_t>(work, UINT32_MAX))};
    if (b[0].key == k) b[0] = e;
    else if (b[1].key == k) {
        b[1] = e;
        if (b[1].work > b[0].work) std::swap(b[0], b[1]);
    } else if (e.work >= b[0].work) {
        b[1] = b[0];
        b[0] = e;
    } else b[1] = e;
}

// Private regions off the board, into the credit (exact: only the difference of the
// reserves matters in this game).
void NormalPlaySolver::reduce(State& s) {
    if (!opt.credit) return;
    const uint64_t free = ~(s.b | s.w | s.h);
    if (std::popcount(free) < opt.region_min_free) return;
    const uint64_t rb = reach(s.b, free), rw = reach(s.w, free);
    if ((rb ^ rw) == 0) return;   // nothing private
    Yolah y;
    y.set_state(s.b, s.w, s.h, 0, 0, uint16_t(s.stm));
    const solo::Split sp = solo::split(y);
    for (int side = 0; side < 2; side++)
        for (const solo::Cluster& c : sp.priv[side]) {
            const int v = solo.value(c.free, c.pieces);
            s.credit += side == Yolah::BLACK ? v : -v;
            s.h |= c.free;
        }
}

// The table's key: the position as far as the result goes. Dead pieces (no free square
// around) and free squares nobody reaches are like holes; the smallest of the 8
// symmetric images (with `canonical`).
uint64_t NormalPlaySolver::key(const State& s, int* sym_used) const {
    uint64_t free = ~(s.b | s.w | s.h), b = s.b, w = s.w;
    if (opt.canonical) {
        const uint64_t live_b = b & grow(free), live_w = w & grow(free);   // a piece with a free neighbour
        b = live_b;
        w = live_w;
        free &= reach(b, free) | reach(w, free);
    }
    uint64_t best = ~0ULL;
    for (int t = 0; t < (opt.canonical ? 8 : 1); t++) {
        const uint64_t k = mix(mix(mix(sym(t, b)) ^ sym(t, w)) ^ sym(t, free)) ^ mix(uint64_t(s.stm) << 32 ^ uint64_t(uint32_t(s.credit + 1000)));
        if (k < best) {
            best = k;
            if (sym_used) *sym_used = t;
        }
    }
    return best;
}

int NormalPlaySolver::search(State s, int alpha, int beta) {
    const uint64_t nodes0 = nodes++;
    reduce(s);
    int image = 0;   // the symmetry that gives the key: the entry's move is written in that image
    const uint64_t k = key(s, &image);
    Move tt_move = Move::none();
    if (const Entry* e = probe(k)) {
        if (e->lo >= beta) return e->lo;
        if (e->hi <= alpha) return e->hi;
        if (e->lo == e->hi) return e->lo;
        alpha = std::max<int>(alpha, e->lo);
        beta = std::min<int>(beta, e->hi);
        if (e->from != e->to) tt_move = from_image(image, e->from, e->to);
    }
    const int alpha0 = alpha;
    Yolah y;
    y.set_state(s.b, s.w, s.h, 0, 0, uint16_t(s.stm));
    Yolah::MoveList ml;
    y.moves(ml);
    const bool board_moves = !(ml.size() == 1 && ml[0] == Move::none());
    const bool spend = s.stm == Yolah::BLACK ? s.credit > 0 : s.credit < 0;
    if (!board_moves && !spend) {   // blocked
        if (s.stm == Yolah::WHITE) return -1;                 // White blocked first: Black wins
        Yolah::MoveList mw;
        y.moves(Yolah::WHITE, mw);
        const bool white_moves = !(mw.size() == 1 && mw[0] == Move::none()) || s.credit < 0;
        return white_moves ? -1 : 0;                          // Black blocked: a White win, or both: a draw
    }
    // the moves: the table's first, then the fewest replies for the opponent first
    Move moves[Yolah::MAX_NB_MOVES];
    int replies[Yolah::MAX_NB_MOVES];
    int n = 0;
    if (board_moves)
        for (Move m : ml) {
            Yolah c = y;
            c.play(m);
            const auto [b0, b1, b2, b3] = c.moves_bb(c.current_player());
            moves[n] = m;
            replies[n] = std::popcount(b0) + std::popcount(b1) + std::popcount(b2) + std::popcount(b3);
            if (m == tt_move) replies[n] = -1;
            n++;
        }
    for (int i = 1; i < n; i++)   // insertion sort by replies
        for (int j = i; j > 0 && replies[j - 1] > replies[j]; j--) { std::swap(moves[j], moves[j - 1]); std::swap(replies[j], replies[j - 1]); }
    int best = -2;
    Move best_move = Move::none();
    for (int i = 0; i <= n; i++) {
        State c = s;
        if (i < n) {
            Yolah yc = y;
            yc.play(moves[i]);
            c.b = yc.bitboard(Yolah::BLACK);
            c.w = yc.bitboard(Yolah::WHITE);
            c.h = yc.empty_bitboard();
        } else {
            if (!spend) break;
            c.credit += s.stm == Yolah::BLACK ? -1 : 1;   // a tempo of the reserve
        }
        c.stm = 1 - s.stm;
        const int v = -search(c, -beta, -alpha);
        if (v > best) {
            best = v;
            if (i < n) best_move = moves[i];
            if (v > alpha) {
                alpha = v;
                if (v >= beta) break;
            }
        }
    }
    // store (bounds from the search window; the move only as a hint)
    int lo = -1, hi = 1;
    if (const Entry* d = probe(k)) { lo = d->lo; hi = d->hi; }
    if (best > alpha0) lo = std::max(lo, best);
    if (best < beta) hi = std::min(hi, best);
    store(k, lo, hi, best_move == Move::none() ? best_move : to_image(image, best_move), nodes - nodes0);
    return best;
}

// Two yes/no questions with the same table rather than one search of the full window:
// "does the side to move win?" (window ]0, 1[), and only if not, "does it at least draw?"
// (]−1, 0[). A null window cuts as soon as a move answers the question (a draw is enough to
// refute a win, a win settles at once), where the full window ]−2, 2[ never cut on a win
// (+1 never reaches 2). Measured on 24 Baby Yolah positions at 20 free squares: −44 % nodes
// against ]−2, 2[, −12 % against ]−1, 1[; asking for the draw first is no better (doc/solving.html).
int NormalPlaySolver::solve(const Yolah& y) {
    const State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    if (search(s, 0, 1) >= 1) return 1;
    return search(s, -1, 0) >= 0 ? 0 : -1;
}

bool NormalPlaySolver::at_least(const Yolah& y, int t) {
    if (t <= -1) return true;
    if (t > 1) return false;
    const State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    return search(s, t - 1, t) >= t;
}

Move NormalPlaySolver::hint(const Yolah& y) {
    State s{y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), int(y.current_player()), 0};
    reduce(s);
    int t = 0;
    const Entry* e = probe(key(s, &t));
    if (!e || e->from == e->to) return Move::none();
    return from_image(t, e->from, e->to);
}
