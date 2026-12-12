#include "endgame_solver.h"
#include "zobrist.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <thread>

EndgameSolver::EndgameSolver(Options options) : options(options) {
    if (options.goal != EndgameGoal::Points && options.goal != EndgameGoal::Keys) {
        rules.targets = options.targets;
        rules.only[0] = options.only[0] & options.targets;
        rules.only[1] = options.only[1] & options.targets;
        for (int s = 0; s < 64; s++) rules.order[s] = options.order[size_t(s)];
        walled = rules.active();
    }
    if (options.reduced && options.goal == EndgameGoal::Points && options.regions && !options.pass_rule)
        points = std::make_unique<PointsSolver>(options.tt_bits, options.threads, options.split_min_free);
    else if (options.tt_bits > 0) {
        table_size = size_t(1) << options.tt_bits;
        table = std::make_unique<Entry[]>(table_size);
    }
}

void EndgameSolver::clear() {
    if (points) points->clear();
    for (size_t i = 0; i < table_size; i++) {
        table[i].check.store(0, std::memory_order_relaxed);
        table[i].data.store(0, std::memory_order_relaxed);
    }
    nb_nodes = 0;
}

// Stores what a search with the window (alpha, beta) learnt: a fail-soft value
// v is an upper bound if v ≤ alpha, a lower bound if v ≥ beta, exact in
// between. The bounds of the same position are merged (both stay true), so the
// entry only gets tighter. A different position in the slot is replaced.
// (With several threads, two stores of the same slot can interleave: the
// entry then holds one of them, or is torn and ignored by probe. Either way
// every bound the table gives is true; at worst a merge is lost.)
void EndgameSolver::store(uint64_t hash, int alpha, int beta, int value, Move move) {
    if (table_size == 0) return;
    int lower = -127, upper = 127;
    Move old = Move::none();
    probe(hash, lower, upper, old);   // a different position, or none: the defaults
    if (value > alpha) lower = std::max(lower, value);
    if (value < beta)  upper = std::min(upper, value);
    if (move == Move::none()) move = old;
    Entry& e = table[hash & (table_size - 1)];
    const uint64_t d = pack(lower, upper, move);
    e.data.store(d, std::memory_order_relaxed);
    e.check.store(hash ^ d, std::memory_order_relaxed);
}

// RAY_BEHIND[sq][to]: when `to` lies on one of the 8 queen rays from sq, the squares of
// that ray from `to` on (away from sq); else none. A piece on sq that can slide through
// `to` loses exactly these squares when `to` gets occupied.
namespace {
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
}   // namespace

// Puts the table's move first (Ordering other than None). The others are sorted
// later, by sort_moves, only if that move has not cut.
// Returns 1 when the table's move was found and put first, else 0.
int EndgameSolver::order_moves(Move tt_move, Yolah::MoveList& moves) const {
    if (options.ordering == Ordering::None || tt_move == Move::none()) return 0;
    for (size_t i = 0; i < moves.size(); i++)
        if (moves[i] == tt_move) {
            std::swap(moves[0], moves[i]);
            return 1;
        }
    return 0;
}

// With Ordering::Fastest, sorts moves[first..] by the number of replies they
// leave the opponent, fewest first. Why it works in an exact search: a move that
// leaves few replies is often a strong one (the opponent is cramped, maybe soon
// blocked), and the subtree after it is small, so even when it is not the best it
// is cheap to refute. Counting the replies needs no move played: a move turns its
// square of departure into a hole (still occupied) and fills its square of
// arrival, so the opponent's moves after it are those of now minus the squares
// each of its pieces loses behind `to` (RAY_BEHIND). The opponent's moves are
// generated once per node instead of once per move.
void EndgameSolver::sort_moves(const Yolah& yolah, Yolah::MoveList& moves, int first, const Worker* w) const {
    const int n = int(moves.size());
    if (options.ordering != Ordering::Fastest || n - first <= 1) return;
    const uint64_t occ = yolah.occupied_squares();
    uint64_t them = yolah.bitboard(Yolah::other_player(yolah.current_player()));
    uint64_t atk[64];
    uint8_t sq[64];
    int k = 0, base = 0;
    while (them) {
        const Square s = pop_lsb(them);
        atk[k] = attacks_bb(s, occ) & ~occ;
        sq[k] = uint8_t(s);
        base += std::popcount(atk[k]);
        k++;
    }
    // the key: fewest replies first, then (ties) the moves that cut most often elsewhere
    // (Keys: a bonus for a move landing next to an enemy key piece, or for our key piece
    // moving to a square with many free neighbours, was tried: pascal_18 3× slower.)
    int64_t replies[Yolah::MAX_NB_MOVES];
    for (int i = first; i < n; i++) {
        const int to = moves[i].to_sq();
        int lost = 0;
        for (int p = 0; p < k; p++) lost += std::popcount(atk[p] & RAY_BEHIND.t[sq[p]][to]);
        replies[i] = (int64_t(base - lost) << 32) - (w ? int64_t(w->hist[moves[i].from_sq()][to]) : 0);
    }
    // insertion sort: a few dozen moves at most
    for (int i = first + 1; i < n; i++) {
        const Move m = moves[i];
        const int64_t r = replies[i];
        int j = i - 1;
        while (j >= first && replies[j] > r) {
            moves[j + 1] = moves[j];
            replies[j + 1] = replies[j];
            j--;
        }
        moves[j + 1] = m;
        replies[j + 1] = r;
    }
}

// The free squares that `pieces` can still reach, through free squares
// (8-connected flood fill: a slide is a chain of steps over free squares).
static uint64_t reach(uint64_t pieces, uint64_t free) {
    auto grow = [](uint64_t b) {
        constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
        const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
        return row | (row << 8) | (row >> 8);
    };
    uint64_t r = grow(pieces) & free, prev = 0;
    while (r != prev) {
        prev = r;
        r = grow(r) & free;
    }
    return r;
}

// The All goal with one side alone (the other blocked for good, passing): can `side`
// (to move in y) take all its targets? A path search with memory, no opponent. Exact cuts:
// every target left must be within its reach (the opponent's targets are walls for good;
// its own later steps are counted as open, they may open); one of its next step's targets
// must be within reach now, the later steps being walls until a next one is taken (only
// its own moves can take one). The moves landing on a target are tried first.
// The ordered steps of `left` (the targets still to take), each reachable from the previous
// one or from `others` (the other moving pieces, which may take it), the later steps being
// walls meanwhile: a necessary condition (the free squares only shrink). Its first step's
// targets in `first`.
static bool chain_ok(const TargetRules& rules, uint64_t left, uint64_t open, uint64_t from, uint64_t others, uint64_t& first) {
    uint64_t by_num[256 + 1] = {};
    int nums[64], nn = 0;
    uint64_t later = 0;   // the ordered targets left
    for (uint64_t b = left; b; b &= b - 1) {
        const int sq = __builtin_ctzll(b);
        const int k = rules.order[sq];
        if (!k) continue;
        if (!by_num[k]) nums[nn++] = k;
        by_num[k] |= uint64_t(1) << sq;
        later |= uint64_t(1) << sq;
    }
    std::sort(nums, nums + nn);
    first = 0;
    for (int i = 0; i < nn; i++) {
        later &= ~by_num[nums[i]];   // the steps after this one: walls until it is taken
        const uint64_t r = reach(from, open & ~later);
        if (!(r & by_num[nums[i]])) return false;
        if (i == 0) first = by_num[nums[i]];
        from = (r & by_num[nums[i]]) | others;   // the next step from this one, or by another piece
    }
    return true;
}

// The ways for one piece at `v` to land on `dst` with no target taken before: the sets of
// squares it lands on meanwhile (they become holes), only those no other way beats. Along
// a path v0 → v1 → … → dst, a square v_j (j ≥ i+2) that v_i could reach in one slide makes
// the path useless: v_i → v_j leaves fewer holes, and the moves after stay legal (more free
// squares). So a path goes on only to squares no earlier square of it reaches (`seen`), and
// stops where dst is reached. `pass`: the squares it may slide over (free, not walls);
// `land`: those it may stop on (pass, not targets). False: more than `budget` steps.
static bool legs(int v, uint64_t pass, uint64_t land, uint64_t dst, uint64_t holes, uint64_t seen, uint64_t* out, int& n, int cap, int& budget) {
    if (--budget < 0) return false;
    const uint64_t a = attacks_bb(Square(v), ~pass) & pass;
    if (a & dst) {
        if (n == cap) return false;
        out[n++] = holes;
        return true;
    }
    for (uint64_t b = a & land & ~seen; b; b &= b - 1) {
        const uint64_t x = b & -b;
        if (!legs(__builtin_ctzll(b), pass & ~x, land & ~x, dst, holes | x, seen | a, out, n, cap, budget)) return false;
    }
    return true;
}

bool EndgameSolver::solo_wins(Worker& w, int at, uint64_t free, int side, uint64_t stuck_mine, uint64_t theirs) {
    ++w.nodes;
    if (--w.lone_left < 0 || stopped(w)) return false;
    const uint64_t me = uint64_t(1) << at;
    const uint64_t left = rules.eligible(side) & free;
    if (!left) return false;   // (as move by move: nothing left to take wins nothing)
    const uint64_t open = free & ~rules.only[1 - side];   // the opponent's targets: walls for good
    if ((reach(me, open) & left) != left) return false;
    uint64_t first;
    if (!chain_ok(rules, left, open, me, 0, first)) return false;
    free = reach(me, free);   // the rest no longer matters
    const uint64_t walls = rules.walls(free, side), pass = free & ~walls;
    const uint64_t avail = left & ~walls;
    if (!(left & (left - 1))) return (reach(me, pass) & left) != 0;   // the last one: any way there
    // Memory: by the targets left (and their walls), the other free squares of positions settled.
    const uint64_t others = free & ~rules.targets;
    SoloSets& e = w.lone->solo[SoloKey{free & rules.targets, at + 64 * side}];
    for (int i = 0; i < e.nw; i++) if (!(e.won[i] & ~others)) return true;
    for (int i = 0; i < e.nl; i++) if (!(others & ~e.lost[i])) return false;
    const uint64_t land = pass & ~rules.targets;
    bool win = false;
    for (uint64_t d = avail; d && !win; d &= d - 1) {
        const uint64_t dst = d & -d;
        constexpr int CAP = 512;
        uint64_t ways[CAP];
        int n = 0, budget = 20000;
        if (!legs(at, pass, land, dst, 0, 0, ways, n, CAP, budget)) {
            // too many paths: move by move from here
            Yolah y;
            const uint64_t mine = stuck_mine | me;
            y.set_state(side == Yolah::BLACK ? mine : theirs, side == Yolah::BLACK ? theirs : mine, ~(free | mine | theirs), 0, 0, uint16_t(side));
            return lone_wins(w, y, side, true);
        }
        // the fewest holes first; a set holding another is beaten by it
        std::sort(ways, ways + n, [](uint64_t a, uint64_t b) { return std::popcount(a) < std::popcount(b); });
        int k = 0;
        for (int i = 0; i < n; i++) {
            bool beaten = false;
            for (int j = 0; j < k && !beaten; j++) beaten = !(ways[j] & ~ways[i]);
            if (!beaten) ways[k++] = ways[i];
        }
        for (int i = 0; i < k && !win; i++) {
            win = solo_wins(w, __builtin_ctzll(dst), free & ~ways[i] & ~dst, side, stuck_mine, theirs);
            if (w.lone_left < 0 || stopped(w)) return false;
        }
    }
    // (e may have moved: the map grew)
    SoloSets& f = w.lone->solo[SoloKey{free & rules.targets, at + 64 * side}];
    if (win) {
        int k = 0;
        for (int i = 0; i < f.nw; i++) if (f.won[i] & ~others) f.won[k++] = f.won[i];   // the larger ones: implied
        f.nw = uint8_t(k);
        if (f.nw < 8) f.won[f.nw++] = others;
        else { f.won[f.rw] = others; f.rw = uint8_t((f.rw + 1) % 8); }
    } else {
        int k = 0;
        for (int i = 0; i < f.nl; i++) if (f.lost[i] & ~others) f.lost[k++] = f.lost[i];   // the smaller ones: implied
        f.nl = uint8_t(k);
        if (f.nl < 24) f.lost[f.nl++] = others;
        else { f.lost[f.rl] = others; f.rl = uint8_t((f.rl + 1) % 24); }
    }
    if (w.lone->solo.size() > (size_t(1) << 20)) w.lone->solo.clear();   // a bound on its memory
    return win;
}

bool EndgameSolver::lone_wins(Worker& w, const Yolah& y, int side, bool general) {
    ++w.nodes;
    if (--w.lone_left < 0 || stopped(w)) return false;
    const uint64_t free = y.free_squares(), mine = y.bitboard(uint8_t(side));
    const uint64_t left = rules.eligible(side) & free;
    const uint64_t open = free & ~rules.only[1 - side];   // the opponent's targets: walls for good
    if ((reach(mine, open) & left) != left) return false;
    // the pieces that can still move (a piece with nothing free around stays so)
    uint64_t mobile = 0;
    for (uint64_t b = mine; b; b &= b - 1) {
        const uint64_t p = b & -b;
        const uint64_t row = p | ((p << 1) & 0xfefefefefefefefeULL) | ((p >> 1) & 0x7f7f7f7f7f7f7f7fULL);
        if ((row | (row << 8) | (row >> 8)) & free) mobile |= p;
    }
    if (!general && std::popcount(mobile) == 1)
        return solo_wins(w, __builtin_ctzll(mobile), free, side, mine & ~mobile, y.bitboard(uint8_t(1 - side)));
    // The key: the moving pieces and the free squares they can still reach; the rest of the
    // board no longer matters (every target left is in there, and so are the walls that count).
    const LoneKey key{mobile, reach(mobile, free), side};
    if (auto it = w.lone->m.find(key); it != w.lone->m.end()) return it->second;
    bool win = false;
    do {
        uint64_t next_steps;
        if (!chain_ok(rules, left, open, mobile, std::popcount(mobile) > 1 ? mobile : 0, next_steps)) break;
        Yolah::MoveList ml;
        if (walled) rules.moves(y, side, ml);
        else y.moves(uint8_t(side), ml);
        if (ml[0] == Move::none()) break;
        // The order: onto a target first, then the nearest to the next step (king steps
        // through the free squares that are not walls now).
        int dist[64];
        std::fill(dist, dist + 64, 99);
        if (next_steps) {
            const uint64_t pass = free & ~rules.walls(y, side);
            uint64_t ring = next_steps, seen = next_steps;
            for (int d = 0; ring; d++) {
                for (uint64_t b = ring; b; b &= b - 1) dist[__builtin_ctzll(b)] = d;
                uint64_t g = ring | ((ring << 1) & 0xfefefefefefefefeULL) | ((ring >> 1) & 0x7f7f7f7f7f7f7f7fULL);
                g = (g | (g << 8) | (g >> 8)) & pass & ~seen;
                seen |= g;
                ring = g;
            }
        }
        Move moves[Yolah::MAX_NB_MOVES];
        int key[Yolah::MAX_NB_MOVES];
        int n = 0;
        for (Move m : ml) {
            moves[n] = m;
            key[n] = (left >> m.to_sq() & 1) ? -1 : dist[m.to_sq()];
            n++;
        }
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && key[j - 1] > key[j]; j--) { std::swap(key[j], key[j - 1]); std::swap(moves[j], moves[j - 1]); }
        for (int i = 0; i < n && !win; i++) {
            const uint64_t to = uint64_t(1) << moves[i].to_sq();
            if ((left & to) && !(left & ~to)) { win = true; break; }   // its last target
            Yolah c = y;
            c.play(moves[i]);
            Yolah d;   // the opponent passes: `side` to move again
            d.set_state(c.bitboard(Yolah::BLACK), c.bitboard(Yolah::WHITE), c.empty_bitboard(), 0, 0, uint16_t(side));
            win = lone_wins(w, d, side);
            if (w.lone_left < 0 || stopped(w)) return false;
        }
    } while (false);
    if (w.lone->m.size() > (size_t(1) << 22)) w.lone->m.clear();   // a bound on its memory
    w.lone->m[key] = win;
    return win;
}

// Keys, one or two plies left (w.keys.left), one side with key pieces: the exact value for
// the side to move (+1, −1), or 0 when not settled here (both sides with key pieces, or
// one already blocked). Defender to move: it holds if one of its moves blocks none of
// its key pieces and (two plies left) leaves none the attacker can block in its last
// move; a mobile key piece means it has a move (no pass). Attacker to move, one ply left:
// it wins if it can block a key piece now, else the limit comes.
int EndgameSolver::keys_last_plies(const Worker& w, const Yolah& yolah) const {
    const int us = yolah.current_player();
    const uint64_t free = yolah.free_squares(), mine = yolah.bitboard(uint8_t(us)), theirs = yolah.bitboard(uint8_t(1 - us));
    const uint64_t k_us = w.keys.pieces[us], k_them = w.keys.pieces[1 - us];
    if ((k_us != 0) == (k_them != 0) || KeyState::any_blocked(k_us | k_them, free)) return 0;
    // one of `keys` blocked now, or with a single free neighbour a piece of `by` reaches
    auto blockable = [](uint64_t keys, uint64_t f, uint64_t by) {
        for (; keys; keys &= keys - 1) {
            const uint64_t a = shift_all_directions(keys & -keys) & f;
            if (!a || (std::has_single_bit(a) && (attacks_bb(Square(std::countr_zero(a)), ~f) & by))) return true;
        }
        return false;
    };
    if (k_them) return w.keys.left == 1 ? (blockable(k_them, free, mine) ? 1 : -1) : 0;
    for (uint64_t b = mine; b; b &= b - 1) {
        const uint64_t from = b & -b;
        for (uint64_t a = attacks_bb(Square(std::countr_zero(b)), ~free) & free; a; a &= a - 1) {
            const uint64_t to = a & -a;
            const uint64_t k = k_us & from ? (k_us ^ from) | to : k_us;
            if (!blockable(k, free ^ to, w.keys.left == 2 ? theirs : 0)) return 1;
        }
    }
    return -1;
}

// Fail-soft alpha-beta on the remaining value (see the header).
int EndgameSolver::search(Worker& w, Yolah& yolah, uint64_t hash, int alpha, int beta) {
    ++w.nodes;
    if (stopped(w)) return 0;
    if (over(yolah)) return 0;
    if (options.goal == EndgameGoal::Keys && (w.keys.left == 1 || w.keys.left == 2)) {
        // The last plies before the limit, key pieces on one side only (the defender; the
        // limit makes it win): settled without a search. A key piece is blocked when its last
        // free neighbour fills, and only a move landing there fills it: a piece of `by` can,
        // in one move, when that square is on one of its rays (rays are reversible).
        const int r = keys_last_plies(w, yolah);
        if (r) return r;
    }
    if (options.goal == EndgameGoal::All && options.lone) {
        // One side blocked for good (nothing free next to its pieces), the other not: the
        // blocked side only passes and can take nothing; the other wins if it can take all
        // its targets alone, else nobody does (0).
        auto grow = [](uint64_t b) {
            constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
            const uint64_t row = b | ((b << 1) & NOT_A) | ((b >> 1) & NOT_H);
            return row | (row << 8) | (row >> 8);
        };
        const uint64_t free = yolah.free_squares();
        const int us = yolah.current_player();
        const bool stuck_us = !(grow(yolah.bitboard(uint8_t(us))) & free), stuck_them = !(grow(yolah.bitboard(uint8_t(1 - us))) & free);
        if (stuck_us != stuck_them) {
            const int lone = stuck_them ? us : 1 - us;
            int v = 0;
            if (!(w.dead >> lone & 1)) {
                Yolah y;
                y.set_state(yolah.bitboard(Yolah::BLACK), yolah.bitboard(Yolah::WHITE), yolah.empty_bitboard(), 0, 0, uint16_t(lone));
                w.lone_left = INT64_MAX;
                v = lone_wins(w, y, lone);
            }
            if (stopped(w)) return 0;
            return lone == us ? v : -v;
        }
        // Both move. A side that wins never sees the opponent take one of its targets (it could
        // no longer take them all), so the opponent's moves only fill free squares; its own
        // moves would all be legal with more free squares: its win is a win alone, from the
        // free squares of now. A side that cannot win alone cannot win (value ≤ 0 for it): cut
        // when that is enough. Within a few nodes (lone_left), else no cut.
        auto loses = [&](int side) {
            if (w.dead >> side & 1) return true;
            if (options.lone_nodes <= 0) return false;
            Yolah y;
            y.set_state(yolah.bitboard(Yolah::BLACK), yolah.bitboard(Yolah::WHITE), yolah.empty_bitboard(), 0, 0, uint16_t(side));
            w.lone_left = options.lone_nodes;
            const bool win = lone_wins(w, y, side);
            return !win && w.lone_left >= 0;
        };
        if (0 <= alpha && loses(us)) return 0;
        if (0 >= beta && loses(1 - us)) return 0;
        if (stopped(w)) return 0;
    }
    const int nb_free = std::popcount(yolah.free_squares());
    const bool brute = nb_free <= options.brute_force_free || table_size == 0;
    // The table: bounds proven by earlier searches of this position.
    Move tt_move = Move::none();
    if (!brute) {
        int lower, upper;
        Move m;
        if (probe(hash, lower, upper, m)) {
            if (lower >= beta)  return lower;
            if (upper <= alpha) return upper;
            if (lower == upper) return lower;
            alpha = std::max(alpha, lower);   // both bounds are true:
            beta  = std::min(beta, upper);    // the window can shrink
            tt_move = m;
        }
    }
    const int alpha_orig = alpha;
    Yolah::MoveList moves;
    gen_moves(yolah, moves);
    // The pass rule. A blocked player stays blocked (a free square never comes
    // back: a piece leaves a hole, and only moves to free squares), so after a
    // pass the opponent plays alone until the end. And when a player must pass
    // while the game is not over, they have lost:
    //   • white to move: black has made one move more and white will make no
    //     other: black wins;
    //   • black to move: the scores are equal and white can still move (the
    //     game is not over), so white will make at least one move more.
    // (The only draw, both blocked at black's turn, is a finished game.) So the
    // final difference of the side to move is ≤ −1, i.e. remaining ≤ −1 −
    // current: an upper bound, enough to fail low whenever it is ≤ alpha —
    // always the case in a win/draw/loss search. No need to search the
    // opponent's solo moves, which is what the exact score would require.
    // (Tested on the move list, generated anyway: free.)
    if (options.goal == EndgameGoal::Points && pass_rule_now && moves[0] == Move::none()) {
        const int upper = -1 - yolah.score(yolah.current_player());
        if (upper <= alpha) return upper;
    }
    // Without the pass rule (any scores, e.g. a puzzle's starting bonus), the
    // same facts give exact bounds when one side is blocked for good (a blocked
    // player stays blocked) and the other plays alone to the end:
    //   • the side to move must pass: the opponent will make at least one more
    //     move (the game is not over) and at most one per free square it can
    //     reach (each move fills one): remaining ∈ [−reach(opponent), −1];
    //   • the opponent is blocked (no free square next to its pieces): we will
    //     make at least one move and at most one per free square we can reach:
    //     remaining ∈ [1, reach(us)].
    // Without them, the solver would search every order of the lone player's
    // moves to find their exact number.
    if (options.goal == EndgameGoal::Keys) {
        // (no bound: the game ends on a key piece blocked, or at the limit, in move_value)
    } else if (options.goal != EndgameGoal::Points) {
        // Targets: only the free squares next to a side's pieces can still be landed on.
        // No target left there for either side: nothing more to win (exact 0).
        // Collect, one side blocked for good: the other takes at most the targets it
        // can reach, maybe none: remaining ∈ [−targets(opponent), 0] when we must
        // pass, ∈ [0, targets(us)] when the opponent is blocked.
        // With walls (TargetRules): a side reaches at most the free squares that are not the
        // opponent's targets (those are walls for good; the others may open), and takes only
        // its eligible targets; a blocked side may be freed later (a wall opening), so the
        // bounds for a blocked side do not hold.
        const uint64_t free = yolah.free_squares();
        const uint8_t us = yolah.current_player(), them = Yolah::other_player(us);
        const uint64_t r_us = reach(yolah.bitboard(us), free & ~rules.only[them]), r_them = reach(yolah.bitboard(them), free & ~rules.only[us]);
        if (options.goal == EndgameGoal::All) {
            // a side can still win only if it can still finish: not dead, and every one of its
            // targets still free within its reach (none left: it would have won on the last)
            auto can = [&](int side, uint64_t r) {
                const uint64_t left = rules.eligible(side) & free;
                return !(w.dead >> side & 1) && left && (left & ~r) == 0;
            };
            if (!can(us, r_us) && !can(them, r_them)) return 0;
        } else if (((r_us & rules.eligible(us)) | (r_them & rules.eligible(them))) == 0) return 0;   // (no owners: every target eligible)
        if (options.goal == EndgameGoal::First) {
            // The first target taken ends the game, so no wall opens before: a side wins only if
            // a target that is not a wall for it can be reached through squares that are not.
            auto can = [&](int side) {
                const uint64_t open = free & ~rules.walls(free, side);
                return (reach(yolah.bitboard(uint8_t(side)), open) & rules.eligible(side)) != 0;
            };
            if (0 <= alpha && !can(us)) return 0;
            if (0 >= beta && !can(them)) return 0;
        }
        if (options.goal == EndgameGoal::Collect) {
            // each side takes at most the targets it can still reach, whoever moves
            const int upper = std::popcount(r_us & rules.eligible(us)), lower = -std::popcount(r_them & rules.eligible(them));
            if (upper <= alpha) return upper;
            if (lower >= beta) return lower;
        }
        if (options.goal == EndgameGoal::Collect && !walled) {
            if (moves[0] == Move::none()) {
                if (0 <= alpha) return 0;
                const int lower = -std::popcount(r_them & options.targets);
                if (lower >= beta) return lower;
            } else if (r_them == 0) {
                if (0 >= beta) return 0;
                const int upper = std::popcount(r_us & options.targets);
                if (upper <= alpha) return upper;
            }
        }
    } else if (!pass_rule_now) {
        const uint64_t free = yolah.free_squares();
        const uint8_t us = yolah.current_player();
        if (moves[0] == Move::none()) {
            if (-1 <= alpha) return -1;
            const int lower = -std::popcount(reach(yolah.bitboard(Yolah::other_player(us)), free));
            if (lower >= beta) return lower;
        } else if (reach(yolah.bitboard(Yolah::other_player(us)), free) == 0) {
            if (1 >= beta) return 1;
            const int upper = std::popcount(reach(yolah.bitboard(us), free));
            if (upper <= alpha) return upper;
        }
    }
    if (options.regions && !brute && options.goal == EndgameGoal::Points && moves[0] != Move::none()) {
        int v;
        const int r = regions_step(w, yolah, moves, alpha, beta, v);
        if (r == 1) {   // nothing contested: exact
            store(hash, v - 1, v + 1, v, Move::none());
            return v;
        }
        if (r == 2) {   // a true bound beyond the window (stored as such: below alpha an upper bound, above beta a lower one)
            store(hash, alpha_orig, beta, v, Move::none());
            return v;
        }
    }
    // The table's move first, alone: the others are sorted only if it does not cut.
    const int sorted_from = brute ? -1 : order_moves(tt_move, moves);
    if (sorted_from == 0) sort_moves(yolah, moves, 0, &w);
    int best = -127;
    Move best_move = Move::none();
    for (size_t i = 0; i < moves.size(); i++) {
        if (i == 1 && sorted_from == 1) sort_moves(yolah, moves, 1, &w);
        // Young brothers wait: the first move alone (it often cuts, and its value
        // narrows the window for the others), then, if it has not cut and some
        // thread is idle, the others shared (split). (Measured: waiting for more
        // moves at the nodes expected to cut, or splitting only deeper, is slower;
        // the extra nodes of the parallel search are those searched after a move
        // that wins, mostly unavoidable.)
        if (i == 1 && options.threads > 1 && nb_free >= options.split_min_free && idle.load(std::memory_order_relaxed) > 0) {
            split(w, yolah, hash, moves, i, alpha, beta, best, best_move);
            if (stopped(w)) return 0;
            break;
        }
        const Move m = moves[i];
        const int v = move_value(w, yolah, hash, m, alpha, beta);
        if (stopped(w)) return 0;
        if (v > best) {
            best = v;
            best_move = m;
            if (v > alpha) {
                alpha = v;
                if (v >= beta) {
                    if (m != Move::none()) w.hist[m.from_sq()][m.to_sq()] += uint32_t(nb_free * nb_free);
                    break;
                }
            }
        }
    }
    if (!brute) store(hash, alpha_orig, beta, best, best_move);
    return best;
}

int EndgameSolver::regions_step(Worker& w, const Yolah& yolah, Yolah::MoveList& moves, int alpha, int beta, int& value) {
    // First the cheap test: the free squares each side can reach (two flood
    // fills). A region one side only reaches is in its reach and not in the
    // other's: none, and there is nothing to do (the common case early on).
    const uint64_t free = yolah.free_squares();
    const uint64_t rb = reach(yolah.bitboard(Yolah::BLACK), free), rw = reach(yolah.bitboard(Yolah::WHITE), free);
    if ((rb ^ rw) == 0) return 0;
    const solo::Split sp = solo::split(yolah);
    const int us = yolah.current_player();
    if (sp.contested == 0) {
        // Every region private (or touched by nobody): each side plays alone.
        int m[2] = {0, 0};
        for (int side = 0; side < 2; side++)
            for (const solo::Cluster& c : sp.priv[side]) m[side] += w.solo->value(c.free, c.pieces);
        value = m[us] - m[1 - us];
        return 1;
    }
    int value_of[64];   // the values of our private clusters, once computed (regions_bounds)
    bool have_values = false;
    if (options.regions_bounds) {
        // Our future moves: at least our reserves (nobody can touch them), at most
        // them plus one per contested free square we reach (each move fills one);
        // the opponent's likewise.
        // (A private region linked to a contested one by a piece is in no cluster: its
        // squares count with the contested ones, at most one move each.)
        int m[2] = {0, 0};
        uint64_t in_clusters[2] = {0, 0};
        for (int side = 0; side < 2; side++)
            for (size_t i = 0; i < sp.priv[side].size(); i++) {
                const solo::Cluster& c = sp.priv[side][i];
                const int v = w.solo->value(c.free, c.pieces);
                if (side == us) value_of[i] = v;
                m[side] += v;
                in_clusters[side] |= c.free;
            }
        have_values = true;
        const uint64_t reach[2] = {rb, rw};
        const int open_us = std::popcount(reach[us] & ~in_clusters[us]), open_them = std::popcount(reach[1 - us] & ~in_clusters[1 - us]);
        const int upper = m[us] + open_us - m[1 - us];
        if (upper <= alpha) { value = upper; return 2; }
        const int lower = m[us] - m[1 - us] - open_them;
        if (lower >= beta) { value = lower; return 2; }
    }
    // One move per private cluster of the side to move: the first that keeps its
    // largest reserve (value − 1 after it). Its pieces only touch that cluster.
    Move keep[64];
    uint64_t pieces_of[64];
    int nc = 0;
    for (size_t i = 0; i < sp.priv[us].size(); i++) {
        const solo::Cluster& c = sp.priv[us][i];
        const int v = have_values ? value_of[i] : w.solo->value(c.free, c.pieces);
        Move best = Move::none();
        for (Move m : moves) {
            const uint64_t from = uint64_t(1) << m.from_sq(), to = uint64_t(1) << m.to_sq();
            if (!(c.pieces & from)) continue;
            if (w.solo->value(c.free & ~to, (c.pieces & ~from) | to) == v - 1) { best = m; break; }
        }
        keep[nc] = best;
        pieces_of[nc++] = c.pieces;
    }
    if (nc == 0) return 0;
    if (options.regions_one_move)   // one kept move for all the clusters together (the first one found)
        for (int c = 0; c < nc; c++)
            if (keep[c] != Move::none()) { for (int d = 0; d < nc; d++) keep[d] = keep[c]; break; }
    size_t n = 0;
    for (size_t i = 0; i < moves.size(); i++) {
        const Move m = moves[i];
        const uint64_t from = uint64_t(1) << m.from_sq();
        bool drop = false;
        for (int c = 0; c < nc; c++)
            if (pieces_of[c] & from) { drop = m != keep[c]; break; }
        if (!drop) moves[n++] = m;
    }
    moves.resize(n);
    return 0;
}

// The table's key of the dead flags (All): two constants xored into the position's hash.
static constexpr uint64_t DEAD_KEY[2] = {0x9e3779b97f4a7c15ULL, 0xc2b2ae3d27d4eb4fULL};

int EndgameSolver::move_value(Worker& w, Yolah& yolah, uint64_t hash, Move m, int alpha, int beta) {
    // a move earns its player one point, a pass none (Points); see move_gain
    const int gain = move_gain(m);
    if (gain == FIRST_WIN) return 1;   // First: on a target, the game is won
    uint64_t child = zobrist::update(hash, yolah.current_player(), m);
    if (options.goal == EndgameGoal::Keys) {
        // The key pieces follow the move; the game ends there on a key piece blocked, or at
        // the limit. The table's key: the old state out, the new one in.
        const int us = yolah.current_player();
        const KeyState saved = w.keys;
        w.keys = saved.after(us, m);
        yolah.play(m);
        int v;
        if (!w.keys.ends(yolah, us, v)) v = -search(w, yolah, child ^ saved.hash() ^ w.keys.hash(), -beta, -alpha);
        yolah.undo(m);
        w.keys = saved;
        return v;
    }
    if (options.goal == EndgameGoal::All && m != Move::none() && (options.targets >> m.to_sq() & 1)) {
        const int us = yolah.current_player(), them = 1 - us;
        const uint64_t bit = uint64_t(1) << m.to_sq();
        // its last target taken, by itself all along: won
        if (!(w.dead >> us & 1) && (rules.eligible(us) & yolah.free_squares() & ~bit) == 0) return 1;
        // a target of nobody: the opponent can no longer take all of its own
        if (!(rules.only[us] & bit) && !(w.dead >> them & 1)) {
            const uint8_t saved = w.dead;
            w.dead |= uint8_t(1 << them);
            yolah.play(m);
            const int v = -search(w, yolah, child ^ DEAD_KEY[them], -beta, -alpha);
            yolah.undo(m);
            w.dead = saved;
            return v;
        }
    }
    yolah.play(m);
    // v = gain − child value; v in (alpha, beta) ⇔ child in (gain − beta, gain − alpha)
    const int v = gain - search(w, yolah, child, gain - beta, gain - alpha);
    yolah.undo(m);
    return v;
}

// ── Sharing the work (options.threads > 1) ──────────────────────────────────
// "Young brothers wait" (YBWC), as in parallel chess and Othello solvers: a
// node's moves after the first are handed out one by one, to the thread that
// split the node (its master) and to the idle threads, which each search a
// move on their own copy of the position and report its value. The node's
// alpha rises as the values come in (later moves get the better window); a
// value ≥ beta sets `cutoff`, which stops every thread below the split point
// (stopped() walks the chain of split points). While its helpers finish, the
// master does not wait idle: it helps at the split points opened below its own
// (by its helpers), the only ones whose end it is waiting for.
void EndgameSolver::split(Worker& w, Yolah& yolah, uint64_t hash, const Yolah::MoveList& moves, size_t first,
                          int& alpha, int beta, int& best, Move& best_move) {
    SplitPoint sp;
    sp.parent = w.sp;
    sp.pos = yolah;
    sp.hash = hash;
    sp.dead = w.dead;
    sp.keys = w.keys;
    sp.nb_moves = moves.size();
    std::copy(moves.begin(), moves.end(), sp.moves);
    sp.next = first;
    sp.alpha = alpha;
    sp.beta = beta;
    sp.best = best;
    sp.best_move = best_move;
    sp.workers = 1;   // the master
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
        // Closed: nothing more is handed out. work_on also returns when the search
        // above is stopped with moves left; no thread may join then, since the
        // split point dies with this call once its helpers have left.
        std::lock_guard lk(sp.m);
        sp.next = sp.nb_moves;
        sp.workers--;
    }
    // The helpers still on a move: help below (only when other split points
    // exist: no lock taken for nothing), else let them run.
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

void EndgameSolver::work_on(Worker& w, SplitPoint& sp) {
    // (All, Keys) the worker's dead flags and key pieces are those of sp while it works here;
    // its own back after: a master that helps another split point while it waits goes on
    // with its node's.
    struct Keep {
        Worker& w;
        uint8_t dead;
        KeyState keys;
        ~Keep() { w.dead = dead; w.keys = keys; }
    } keep{w, w.dead, w.keys};
    for (;;) {
        size_t i;
        int a;
        {
            std::lock_guard lk(sp.m);
            if (!sp.open()) return;
            i = sp.next++;
            a = sp.alpha;
        }
        Yolah y = sp.pos;
        w.dead = sp.dead;
        w.keys = sp.keys;
        const int v = move_value(w, y, sp.hash, sp.moves[i], a, sp.beta);
        if (stopped(w)) return;   // the stop flag, or a cutoff here or above: the value is not wanted
        std::lock_guard lk(sp.m);
        if (v > sp.best) {
            sp.best = v;
            sp.best_move = sp.moves[i];
            if (v > sp.alpha) {
                sp.alpha = v;
                if (v >= sp.beta) sp.cutoff.store(true, std::memory_order_relaxed);
            }
        }
    }
}

// Joins an open split point (the shallowest: the most work), below `under`
// when given (a master waiting for its helpers). Joining under sp_mutex: a
// split point leaves `active` (and its master's stack) only once closed and
// left by all, and a closed one never opens again.
bool EndgameSolver::help(Worker& w, const SplitPoint* under) {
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
    // The last access: once the count is 0, the master may return and the split
    // point (on its stack) is gone, so no lock of sp->m around it.
    sp->workers.fetch_sub(1, std::memory_order_release);
    w.sp = saved;
    return true;
}

void EndgameSolver::helper_loop(Worker& w) {
    while (solving.load(std::memory_order_acquire)) {
        uint64_t gen;
        {
            std::lock_guard lk(sp_mutex);
            gen = split_gen;
        }
        if (help(w, nullptr)) continue;
        idle.fetch_add(1, std::memory_order_relaxed);
        {
            // Asleep until a new split point or the end of the solve (a split made
            // between help() and here is seen through split_gen: no lost wake-up).
            std::unique_lock lk(sp_mutex);
            sp_cv.wait_for(lk, std::chrono::microseconds(200), [&] { return split_gen != gen || !solving.load(std::memory_order_relaxed); });
        }
        idle.fetch_sub(1, std::memory_order_relaxed);
    }
}

// Root: the same loop, keeping the best move. Values are converted between the
// final score difference (what the caller wants) and the remaining part (what
// the search computes): final = current difference + remaining.
EndgameSolver::Result EndgameSolver::solve(const Yolah& position, bool wld_only, const std::atomic_bool* stop_flag, const int* current_value, uint8_t dead,
                                           const KeyState* keys_now, const int* at_least) {
    stop = stop_flag;
    limit_hit.store(false, std::memory_order_relaxed);
    Yolah yolah = position;
    Result res;
    // The value so far: given by the caller, or the score difference of the position
    // (Points). With the target goals the scores count moves, not targets: 0.
    const int current = current_value ? *current_value : options.goal == EndgameGoal::Points ? yolah.score(yolah.current_player()) : 0;
    // The pass rule holds only for the scores of a normal game (black one point ahead
    // when white is to move, equal otherwise) and only when the caller adds nothing:
    // anything else (a puzzle's bonus, a value passed in) and it would give a false
    // bound; the bounds without it are exact whatever the scores.
    {
        const auto [b, wh] = yolah.score();
        const bool normal = int(b) - int(wh) == (yolah.current_player() == Yolah::WHITE ? 1 : 0);
        pass_rule_now = options.pass_rule && !current_value && normal;
    }
    if (over(yolah)) {
        res.value = current;
        res.complete = true;
        return res;
    }
    // Window on the remaining value. WLD: final in (−1, 1) ⇔ remaining in
    // (−1 − current, 1 − current): the search only has to tell < 0, 0, > 0.
    // at_least t: final ≥ t ⇔ remaining ≥ t − current, the null window (t − 1 − current, t − current).
    int alpha = at_least ? *at_least - 1 - current : wld_only ? -1 - current : -127;
    const int beta = at_least ? *at_least - current : wld_only ? 1 - current : 127;
    if (points) {
        const int v = points->solve(yolah, alpha, beta, !at_least, stop, node_limit, res.complete, res.move, res.nodes);
        res.value = current + v;
        nb_nodes += res.nodes;
        return res;
    }
    if (options.goal != EndgameGoal::All) dead = 0;
    const KeyState keys = options.goal == EndgameGoal::Keys && keys_now ? *keys_now : KeyState{};
    if (options.goal == EndgameGoal::Keys && keys.left == 0) {   // at the limit already
        res.value = current + keys.at_limit(yolah.current_player());
        res.complete = true;
        return res;
    }
    const uint64_t hash = zobrist::hash(yolah) ^ (dead & 1 ? DEAD_KEY[0] : 0) ^ (dead & 2 ? DEAD_KEY[1] : 0) ^ (options.goal == EndgameGoal::Keys ? keys.hash() : 0);
    Yolah::MoveList moves;
    gen_moves(yolah, moves);
    Move tt_move = Move::none();
    if (table_size) {
        int lower, upper;
        Move m;
        if (probe(hash, lower, upper, m)) tt_move = m;
    }
    const int sorted_from = order_moves(tt_move, moves);   // the table's move alone first, as in search
    if (sorted_from == 0) sort_moves(yolah, moves, 0);
    // The helpers of this solve: they wait for split points until it ends.
    std::vector<Worker> workers(std::max(1, options.threads));
    if (options.regions)   // a cluster solver per thread, kept between solves
        for (size_t k = 0; k < workers.size(); k++) {
            if (solos.size() <= k) solos.push_back(std::make_unique<solo::Solver>());
            workers[k].solo = solos[k].get();
        }
    if (options.goal == EndgameGoal::All && options.lone)   // the lone side's memory, per thread, kept between solves
        for (size_t k = 0; k < workers.size(); k++) {
            if (lones.size() <= k) lones.push_back(std::make_unique<LoneMemo>());
            workers[k].lone = lones[k].get();
        }
    std::vector<std::thread> helpers;
    solving.store(true, std::memory_order_release);
    for (size_t k = 1; k < workers.size(); k++) helpers.emplace_back([this, &workers, k] { helper_loop(workers[k]); });
    Worker& w = workers[0];
    w.dead = dead;
    w.keys = keys;
    int best = -127;
    bool complete = true;
    for (size_t i = 0; i < moves.size(); i++) {
        if (i == 1 && sorted_from == 1) sort_moves(yolah, moves, 1);
        if (i == 1 && options.threads > 1) {   // the root too: its first move alone, then shared
            split(w, yolah, hash, moves, 1, alpha, beta, best, res.move);
            if (stopped(w)) complete = false;
            break;
        }
        const Move m = moves[i];
        const int v = move_value(w, yolah, hash, m, alpha, beta);
        if (stopped(w)) { complete = false; break; }
        if (v > best) {
            best = v;
            res.move = m;
            if (v > alpha) {
                alpha = v;
                if (v >= beta) break;           // WLD: a win is enough
            }
        }
    }
    {
        std::lock_guard lk(sp_mutex);   // under the lock: a helper about to sleep sees it
        solving.store(false, std::memory_order_release);
    }
    sp_cv.notify_all();
    for (auto& h : helpers) h.join();
    for (const Worker& x : workers) res.nodes += x.nodes;
    nb_nodes += res.nodes;
    if (!complete) {
        res.move = Move::none();
        return res;                             // complete = false
    }
    res.value = current + best;
    res.complete = true;
    return res;
}
