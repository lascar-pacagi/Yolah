#include "points_solver.h"
#include "magic.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <thread>

namespace {
uint64_t grow(uint64_t b) {
    constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
    const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
    return row | (row << 8) | (row >> 8);
}
// The free squares the pieces can reach, step by step.
uint64_t reach(uint64_t pieces, uint64_t free) {
    uint64_t r = grow(pieces) & free, prev = 0;
    while (r != prev) { prev = r; r = grow(r) & free; }
    return r;
}

// The 8 symmetries of the board: t's bits, transpose (4), mirror the files (2), flip the ranks (1).
uint64_t flip_v(uint64_t x) { return __builtin_bswap64(x); }
uint64_t mirror_h(uint64_t x) {
    constexpr uint64_t k1 = 0x5555555555555555ULL, k2 = 0x3333333333333333ULL, k4 = 0x0f0f0f0f0f0f0f0fULL;
    x = ((x >> 1) & k1) | ((x & k1) << 1);
    x = ((x >> 2) & k2) | ((x & k2) << 2);
    return ((x >> 4) & k4) | ((x & k4) << 4);
}
uint64_t transpose(uint64_t x) {
    constexpr uint64_t k1 = 0x5500550055005500ULL, k2 = 0x3333000033330000ULL, k4 = 0x0f0f0f0f00000000ULL;
    uint64_t t = k4 & (x ^ (x << 28)); x ^= t ^ (t >> 28);
    t = k2 & (x ^ (x << 14)); x ^= t ^ (t >> 14);
    t = k1 & (x ^ (x << 7));  x ^= t ^ (t >> 7);
    return x;
}
uint64_t sym(int t, uint64_t x) {
    if (t & 4) x = transpose(x);
    if (t & 2) x = mirror_h(x);
    if (t & 1) x = flip_v(x);
    return x;
}
uint64_t unsym(int t, uint64_t x) {
    if (t & 1) x = flip_v(x);
    if (t & 2) x = mirror_h(x);
    if (t & 4) x = transpose(x);
    return x;
}
int sym_sq(int t, int sq) { return std::countr_zero(sym(t, uint64_t(1) << sq)); }
int unsym_sq(int t, int sq) { return std::countr_zero(unsym(t, uint64_t(1) << sq)); }
uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// RAY_BEHIND[sq][to]: the squares of the ray from sq through `to`, from `to` on (as
// EndgameSolver's): a piece on sq loses them when `to` gets occupied.
struct RayBehind {
    uint64_t t[64][64] = {};
    RayBehind() {
        for (int sq = 0; sq < 64; sq++)
            for (int dr = -1; dr <= 1; dr++)
                for (int df = -1; df <= 1; df++) {
                    if (!dr && !df) continue;
                    for (int r = sq / 8 + dr, f = sq % 8 + df; r >= 0 && r < 8 && f >= 0 && f < 8; r += dr, f += df) {
                        uint64_t behind = 0;
                        for (int r2 = r, f2 = f; r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8; r2 += dr, f2 += df) behind |= uint64_t(1) << (r2 * 8 + f2);
                        t[sq][r * 8 + f] = behind;
                    }
                }
    }
};
const RayBehind RAY_BEHIND;

// The moves the defender is sure to make in the free squares f whatever the attacker
// does. Each defender piece gets free neighbours of its own (disjoint, at king distance
// 1: moving there blocks no other reserved square's ray): pairs first (k2), then single
// squares (k1), out of the attacker's first moves when possible (att_1). A pair always
// gives a move (the attacker takes one square, the defender the other); of the singles,
// each turn costs at most two (one taken by the attacker, one played). With the defender
// to move: k2 + ⌈k1/2⌉. With the attacker to move: k2 + ⌊k1/2⌋, or ⌈k1/2⌉ when there is
// no pair and the attacker cannot take a single at once (with a pair it can play there
// first and threaten a single next).
int guaranteed_moves(uint64_t f, uint64_t defender, uint64_t attacker, bool attacker_to_move) {
    const uint64_t occ = ~f;
    uint64_t att_1 = 0;
    for (uint64_t ps = attacker; ps; ps &= ps - 1) att_1 |= attacks_bb(Square(std::countr_zero(ps)), occ) & f;
    uint64_t nbr[16];
    int np = 0;
    for (uint64_t ps = defender; ps; ps &= ps - 1)
        if (const uint64_t n = grow(ps & -ps) & f) nbr[np++] = n;
    uint64_t used = 0;
    bool taken[16] = {};
    int k2 = 0, k1 = 0, k1_in_att = 0;
    for (;;) {   // pairs: the piece with the fewest free neighbours (≥ 2) first
        int best_i = -1, best_c = 999;
        for (int i = 0; i < np; i++) {
            if (taken[i]) continue;
            const int c = std::popcount(nbr[i] & ~used);
            if (c >= 2 && c < best_c) { best_c = c; best_i = i; }
        }
        if (best_i < 0) break;
        taken[best_i] = true;
        uint64_t avail = nbr[best_i] & ~used;
        const uint64_t s1 = avail & -avail;
        avail &= avail - 1;
        used |= s1 | (avail & -avail);
        k2++;
    }
    for (int i = 0; i < np; i++) {
        if (taken[i]) continue;
        const uint64_t avail = nbr[i] & ~used;
        if (!avail) continue;
        const uint64_t safe = avail & ~att_1;
        const uint64_t pick = safe ? safe & -safe : avail & -avail;
        used |= pick;
        k1++;
        k1_in_att += (pick & att_1) != 0;
    }
    if (!attacker_to_move) return k2 + (k1 + 1) / 2;
    if (k2 == 0 && k1 > 0 && k1_in_att == 0) return (k1 + 1) / 2;
    return k2 + k1 / 2;
}
}  // namespace

PointsSolver::PointsSolver(int tt_bits, int threads, int split_min_free) : threads(std::max(1, threads)), split_min_free(split_min_free) {
    const size_t size = size_t(1) << std::max(tt_bits, 1);
    table = std::make_unique<Entry[]>(size);
    mask = (size - 1) & ~size_t(1);
}

void PointsSolver::clear() {
    for (size_t i = 0; i <= (mask | 1); i++) {
        table[i].check.store(0, std::memory_order_relaxed);
        table[i].data.store(0, std::memory_order_relaxed);
    }
}

namespace {
bool read_slot(const std::atomic<uint64_t>& check, const std::atomic<uint64_t>& data, uint64_t key, uint64_t& d) {
    d = data.load(std::memory_order_relaxed);
    const uint64_t c = check.load(std::memory_order_relaxed);
    return (d & (uint64_t(1) << 63)) && (c ^ d) == key;
}
uint32_t work_of(uint64_t d) { return uint32_t(d >> 28); }
}  // namespace

bool PointsSolver::probe(uint64_t key, int& lo, int& hi, Move& m) const {
    const Entry* b = &table[key & mask];
    uint64_t d;
    if (!read_slot(b[0].check, b[0].data, key, d) && !read_slot(b[1].check, b[1].data, key, d)) return false;
    lo = int8_t(d & 0xFF);
    hi = int8_t((d >> 8) & 0xFF);
    const int fr = int((d >> 16) & 63), to = int((d >> 22) & 63);
    m = fr != to ? Move(Square(fr), Square(to)) : Move::none();
    return true;
}

// Merges the bounds learnt with the window (alpha, beta) into the entry of `key`; the
// move goes to the canonical frame (sym). Slot 0 keeps the costliest position, slot 1 the latest.
void PointsSolver::store(uint64_t key, int alpha, int beta, int val, Move m, int sym, uint64_t work) {
    int cf = 0, ct = 0;
    if (m != Move::none()) { cf = sym_sq(sym, m.from_sq()); ct = sym_sq(sym, m.to_sq()); }
    int lo = -127, hi = 127;
    Move old = Move::none();
    if (probe(key, lo, hi, old) && cf == ct && old != Move::none()) { cf = old.from_sq(); ct = old.to_sq(); }
    if (val > alpha) lo = std::max(lo, val);
    if (val < beta) hi = std::min(hi, val);
    const uint32_t w = uint32_t(std::min<uint64_t>(work, 0xFFFFFFFFULL));
    const uint64_t d = VALID | uint64_t(uint8_t(int8_t(lo))) | uint64_t(uint8_t(int8_t(hi))) << 8 | uint64_t(cf) << 16 | uint64_t(ct) << 22 | uint64_t(w) << 28;
    Entry* b = &table[key & mask];
    auto put = [](Entry& e, uint64_t data, uint64_t check) {
        e.data.store(data, std::memory_order_relaxed);
        e.check.store(check, std::memory_order_relaxed);
    };
    uint64_t d0;
    if (read_slot(b[0].check, b[0].data, key, d0)) return put(b[0], d, key ^ d);
    const uint64_t c0 = b[0].check.load(std::memory_order_relaxed);
    if ((d0 & VALID) && w < work_of(d0)) return put(b[1], d, key ^ d);   // slot 0 keeps its costlier position
    if (d0 & VALID) put(b[1], d0, c0);                                  // slot 0's position moves down (a torn pair stays ignored)
    put(b[0], d, key ^ d);
}

bool PointsSolver::stopped(Worker& w) {
    if (aborted.load(std::memory_order_relaxed)) return true;
    if ((stop && stop->load(std::memory_order_relaxed)) || (node_limit && w.nodes >= node_limit)) {
        aborted.store(true, std::memory_order_relaxed);
        return true;
    }
    for (const SplitPoint* p = w.sp; p; p = p->parent)
        if (p->cutoff.load(std::memory_order_relaxed)) return true;
    return false;
}

// The private clusters of both sides into the credit, their squares off the board. false:
// stopped inside the cluster solver (the credit meaningless).
bool PointsSolver::reduce(solo::Solver& solo, State& s) {
    if (!s.free) return true;
    if ((reach(s.mine, s.free) ^ reach(s.theirs, s.free)) == 0) return true;
    Yolah y;
    y.set_state(s.mine, s.theirs, ~(s.mine | s.theirs | s.free), 0, 0, 0);   // the side to move as Black
    const solo::Split sp = solo::split(y);
    for (const auto& c : sp.priv[0]) { s.credit += solo.value(c.free, c.pieces); s.free &= ~c.free; }
    for (const auto& c : sp.priv[1]) { s.credit -= solo.value(c.free, c.pieces); s.free &= ~c.free; }
    return !solo.interrupted();
}

// The key of the reduced state (dead pieces and squares nobody reaches left out), the
// smallest over the 8 symmetries (sym: the one used); no side in it.
uint64_t PointsSolver::make_key(const State& s, int& sym_used) {
    uint64_t f = s.free;
    const uint64_t m = s.mine & grow(f), th = s.theirs & grow(f);
    f &= reach(m, f) | reach(th, f);
    const uint64_t c_mix = mix(uint64_t(uint32_t(s.credit + 1000)));
    uint64_t best = ~uint64_t(0);
    sym_used = 0;
    for (int t = 0; t < 8; t++) {
        const uint64_t k = mix(mix(mix(sym(t, m)) ^ sym(t, th)) ^ sym(t, f)) ^ c_mix;
        if (k < best) { best = k; sym_used = t; }
    }
    return best ? best : 1;
}

// By 2 × the opponent's replies after the move − our moves after it, then the history.
// Both counts from the attacks of the node, minus what the move's landing square
// blocks behind it (RAY_BEHIND), plus the moving piece's new attacks.
void PointsSolver::sort_moves(const State& s, Move* moves, int first, int n, const Worker& w) const {
    if (n - first <= 1) return;
    const uint64_t f = s.free, occ = ~f;
    uint64_t atk[16], own_atk[16];
    uint8_t sq[16], own_sq[16];
    int k_opp = 0, base_opp = 0, k_own = 0, base_own = 0;
    for (uint64_t th = s.theirs; th; th &= th - 1) {
        const Square p = Square(std::countr_zero(th));
        atk[k_opp] = attacks_bb(p, occ) & f;
        sq[k_opp] = uint8_t(p);
        base_opp += std::popcount(atk[k_opp++]);
    }
    for (uint64_t mp = s.mine; mp; mp &= mp - 1) {
        const Square p = Square(std::countr_zero(mp));
        own_atk[k_own] = attacks_bb(p, occ) & f;
        own_sq[k_own] = uint8_t(p);
        base_own += std::popcount(own_atk[k_own++]);
    }
    int64_t keys[Yolah::MAX_NB_MOVES];
    for (int i = first; i < n; i++) {
        const int fr = moves[i].from_sq(), to = moves[i].to_sq();
        int opp_after = base_opp;
        for (int p = 0; p < k_opp; p++) opp_after -= std::popcount(atk[p] & RAY_BEHIND.t[sq[p]][to]);
        const uint64_t f_after = f & ~(uint64_t(1) << to);
        int own_after = base_own + std::popcount(attacks_bb(Square(to), ~f_after) & f_after);
        for (int p = 0; p < k_own; p++)
            own_after -= std::popcount(own_sq[p] == fr ? own_atk[p] : own_atk[p] & RAY_BEHIND.t[own_sq[p]][to]);
        keys[i] = (int64_t(2 * opp_after - own_after) << 32) - int64_t(w.hist[fr][to]);
    }
    for (int i = first + 1; i < n; i++) {
        const Move mv = moves[i];
        const int64_t kv = keys[i];
        int j = i - 1;
        for (; j >= first && keys[j] > kv; j--) { moves[j + 1] = moves[j]; keys[j + 1] = keys[j]; }
        moves[j + 1] = mv;
        keys[j + 1] = kv;
    }
}

// Move idx of the node: a board move (idx < n_board) or the tempo.
int PointsSolver::eval_move(Worker& w, const State& s, int idx, int n_board, const Move* moves, int alpha, int beta) {
    if (idx < n_board) {
        const uint64_t fb = uint64_t(1) << moves[idx].from_sq(), tb = uint64_t(1) << moves[idx].to_sq();
        return 1 - search(w, State{s.theirs, (s.mine & ~fb) | tb, s.free & ~tb, -s.credit}, 1 - beta, 1 - alpha);
    }
    return 1 - search(w, State{s.theirs, s.mine, s.free, -(s.credit - 1)}, 1 - beta, 1 - alpha);
}

int PointsSolver::search(Worker& w, State s, int alpha, int beta) {
    const uint64_t nodes0 = w.nodes++;
    if (stopped(w)) return 0;
    if (!reduce(*w.solo, s)) {
        aborted.store(true, std::memory_order_relaxed);
        return 0;
    }
    uint64_t f = s.free;
    s.mine &= grow(f);
    s.theirs &= grow(f);
    f &= reach(s.mine, f) | reach(s.theirs, f);
    s.free = f;
    if (!f) return s.credit;
    // (contested squares left: both sides have a move in them, the private ones are gone)
    const int nf = std::popcount(f);
    if (s.credit + nf <= alpha) return s.credit + nf;
    if (s.credit - nf >= beta) return s.credit - nf;

    int sym_t = 0;
    const uint64_t k = make_key(s, sym_t);
    Move tt_move = Move::none();
    {
        int lo, hi;
        Move tm;
        if (probe(k, lo, hi, tm)) {
            if (lo >= beta) return lo;
            if (hi <= alpha) return hi;
            if (lo == hi) return lo;
            alpha = std::max(alpha, lo);
            beta = std::min(beta, hi);
            if (tm != Move::none()) tt_move = Move(Square(unsym_sq(sym_t, tm.from_sq())), Square(unsym_sq(sym_t, tm.to_sq())));
        }
    }
    const int alpha0 = alpha;
    if (nf >= 2) {   // guaranteed moves, only near the window (cheap enough then)
        if (s.credit + nf - 8 <= alpha) {
            const int up = s.credit + nf - 2 * guaranteed_moves(f, s.theirs, s.mine, true);
            if (up <= alpha) { store(k, alpha0, beta, up, Move::none(), sym_t, 1); return up; }
        }
        if (s.credit - nf + 8 >= beta) {
            const int lo = s.credit + 2 * guaranteed_moves(f, s.mine, s.theirs, false) - nf;
            if (lo >= beta) { store(k, alpha0, beta, lo, Move::none(), sym_t, 1); return lo; }
        }
    }

    Move moves[Yolah::MAX_NB_MOVES];
    int n = 0;
    const uint64_t occ = ~f;
    for (uint64_t ps = s.mine; ps; ps &= ps - 1) {
        const int from = std::countr_zero(ps);
        for (uint64_t to = attacks_bb(Square(from), occ) & f; to; to &= to - 1) moves[n++] = Move(Square(from), Square(std::countr_zero(to)));
    }
    const int total_moves = n + (s.credit > 0 ? 1 : 0);
    int sorted_from = 0;
    if (tt_move != Move::none())
        for (int i = 0; i < n; i++)
            if (moves[i] == tt_move) { std::swap(moves[0], moves[i]); sorted_from = 1; break; }
    if (sorted_from == 0) sort_moves(s, moves, 0, n, w);

    int best = -127;
    Move best_move = Move::none();
    for (int i = 0; i < total_moves; i++) {
        if (i == 1 && sorted_from == 1) sort_moves(s, moves, 1, n, w);
        if (i == 1 && threads > 1 && nf >= split_min_free && idle.load(std::memory_order_relaxed) > 0) {
            split(w, s, moves, n, total_moves, i, alpha, beta, best, best_move);
            if (stopped(w)) return 0;
            break;
        }
        const int v = eval_move(w, s, i, n, moves, alpha, beta);
        if (stopped(w)) return 0;
        if (v > best) {
            best = v;
            best_move = i < n ? moves[i] : Move::none();
            if (v > alpha) {
                alpha = v;
                if (v >= beta) {
                    if (i < n) w.hist[moves[i].from_sq()][moves[i].to_sq()] += uint32_t(nf * nf);
                    break;
                }
            }
        }
    }
    store(k, alpha0, beta, best, best_move, sym_t, w.nodes - nodes0);
    return best;
}

void PointsSolver::split(Worker& w, const State& s, const Move* moves, int n_board, int total_moves, int first, int& alpha, int beta, int& best, Move& best_move) {
    SplitPoint sp;
    sp.parent = w.sp;
    sp.s = s;
    sp.n_board = n_board;
    sp.total_moves = total_moves;
    std::copy(moves, moves + n_board, sp.moves);
    sp.next = first;
    sp.alpha = alpha;
    sp.beta = beta;
    sp.best = best;
    sp.best_move = best_move;
    sp.workers = 1;
    {
        std::lock_guard lk(sp_mutex);
        active.push_back(&sp);
        nb_active.store(int(active.size()), std::memory_order_relaxed);
        split_gen++;
    }
    sp_cv.notify_all();
    w.sp = &sp;
    work_on(w, sp);
    {
        std::lock_guard lk(sp.m);
        sp.next = sp.total_moves;
        sp.workers--;
    }
    while (sp.workers.load(std::memory_order_acquire) > 0)
        if (nb_active.load(std::memory_order_relaxed) <= 1 || !help(w, &sp)) std::this_thread::yield();
    {
        std::lock_guard lk(sp_mutex);
        active.erase(std::find(active.begin(), active.end(), &sp));
        nb_active.store(int(active.size()), std::memory_order_relaxed);
    }
    w.sp = sp.parent;
    alpha = sp.alpha;
    best = sp.best;
    best_move = sp.best_move;
}

void PointsSolver::work_on(Worker& w, SplitPoint& sp) {
    for (;;) {
        int i, a;
        {
            std::lock_guard lk(sp.m);
            if (!sp.open()) return;
            i = sp.next++;
            a = sp.alpha;
        }
        const int v = eval_move(w, sp.s, i, sp.n_board, sp.moves, a, sp.beta);
        if (stopped(w)) return;
        std::lock_guard lk(sp.m);
        if (v > sp.best) {
            sp.best = v;
            sp.best_move = i < sp.n_board ? sp.moves[i] : Move::none();
            if (v > sp.alpha) {
                sp.alpha = v;
                if (v >= sp.beta) sp.cutoff.store(true, std::memory_order_relaxed);
            }
        }
    }
}

// Joins an open split point (under `under` only, when given: a master waiting for its
// helpers works below its own node).
bool PointsSolver::help(Worker& w, const SplitPoint* under) {
    SplitPoint* sp = nullptr;
    {
        std::lock_guard lk(sp_mutex);
        for (SplitPoint* c : active) {
            if (under) {
                const SplitPoint* p = c->parent;
                while (p && p != under) p = p->parent;
                if (!p) continue;
            }
            std::lock_guard lk2(c->m);
            if (c->open()) { c->workers++; sp = c; break; }
        }
    }
    if (!sp) return false;
    SplitPoint* saved = w.sp;
    w.sp = sp;
    work_on(w, *sp);
    sp->workers.fetch_sub(1, std::memory_order_release);
    w.sp = saved;
    return true;
}

void PointsSolver::helper_loop(Worker& w) {
    while (solving.load(std::memory_order_acquire)) {
        uint64_t gen;
        { std::lock_guard lk(sp_mutex); gen = split_gen; }
        if (help(w, nullptr)) continue;
        idle.fetch_add(1, std::memory_order_relaxed);
        {
            std::unique_lock lk(sp_mutex);
            sp_cv.wait_for(lk, std::chrono::microseconds(200), [&] { return split_gen != gen || !solving.load(std::memory_order_relaxed); });
        }
        idle.fetch_sub(1, std::memory_order_relaxed);
    }
}

// One search from s with all the threads (the others help at the split points).
int PointsSolver::run(std::vector<Worker>& workers, const State& s, int alpha, int beta) {
    std::vector<std::thread> helpers;
    solving.store(true, std::memory_order_release);
    for (size_t k = 1; k < workers.size(); k++) helpers.emplace_back([this, &workers, k] { helper_loop(workers[k]); });
    const int v = search(workers[0], s, alpha, beta);
    {
        std::lock_guard lk(sp_mutex);
        solving.store(false, std::memory_order_release);
    }
    sp_cv.notify_all();
    for (auto& h : helpers) h.join();
    return v;
}

int PointsSolver::solve(const Yolah& y, int alpha, int beta, bool want_move, const std::atomic_bool* stop_flag, uint64_t limit, bool& complete, Move& best, uint64_t& nodes) {
    stop = stop_flag;
    node_limit = limit;
    aborted.store(false, std::memory_order_relaxed);
    std::vector<Worker> workers(static_cast<size_t>(threads));
    for (size_t k = 0; k < workers.size(); k++) {
        if (solos.size() <= k) solos.push_back(std::make_unique<solo::Solver>());
        workers[k].solo = solos[k].get();
        solos[k]->stop = stop_flag;   // (a lone piece's region can take minutes)
        solos[k]->resume();
    }
    const uint8_t us = y.current_player(), them = Yolah::other_player(us);
    const State root{y.bitboard(us), y.bitboard(them), y.free_squares(), 0};
    const int v = run(workers, root, alpha, beta);
    // The move: the first of y's moves (the table's first) that reaches the value found, or
    // beta above the window: 1 − (its child's value) ≥ t, a null window on the child.
    best = Move::none();
    Yolah::MoveList ml;
    y.moves(ml);
    if (want_move && !aborted.load() && ml.size() && ml[0] != Move::none()) {
        best = ml[0];
        if (v > alpha) {
            State r = root;
            reduce(*solos[0], r);
            int st, lo, hi;
            Move tm;
            std::vector<Move> order(ml.begin(), ml.end());
            if (probe(make_key(r, st), lo, hi, tm) && tm != Move::none()) {
                const Move m{Square(unsym_sq(st, tm.from_sq())), Square(unsym_sq(st, tm.to_sq()))};
                if (auto it = std::find(order.begin(), order.end(), m); it != order.end()) std::rotate(order.begin(), it, it + 1);
            }
            const int t = std::min(v, beta);
            for (Move m : order) {
                Yolah c = y;
                c.play(m);
                const State cs{c.bitboard(them), c.bitboard(us), c.free_squares(), 0};
                const int r_c = run(workers, cs, 1 - t, 2 - t);
                if (aborted.load()) break;
                if (r_c <= 1 - t) { best = m; break; }
            }
        }
    }
    nodes = 0;
    for (const auto& w : workers) nodes += w.nodes;
    for (auto& so : solos) so->stop = nullptr;   // (the flag may not outlive the call)
    complete = !aborted.load();
    return v;
}
