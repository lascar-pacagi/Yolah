// puzzle_gen_main.cpp — candidate puzzles from real games, for the app's editor
// (a human then keeps the good ones).
//
//   ./puzzle_gen GAMES... [--out DIR] [--goals points,collect,first,all,keys] [--free 10-20]
//                [--positions 600] [--tries 6] [--n 20] [--threads T] [--nodes 30000000]
//                [--min-rank 2] [--seed 1] [--block | --block-shut] [--retro K] [--walks W] [--random | --scenes]
//                [--order] [--owners] [--keys defend,hunt,race] [--max-turns 10] [--lone]
//
// GAMES: game files of data/generate_games (or directories of them). From each of
// --positions games picked at random, one position with a number of free squares
// in --free, the side to move being the puzzle's player. Every legal move is
// solved EXACTLY (player/endgame_solver.h, the app's options: no pass rule,
// private regions), which gives each move's value for the goal:
//   points   the final score difference (the scores so far become the bonuses,
//            the smaller one set to 0);
//   collect  targets taken, player − opponent (--tries random sets of 2 to 5
//            target squares per position);
//   first    +1 the player lands on a target first, −1 the opponent, 0 nobody
//            (--tries random sets of 1 to 3 targets; none reachable at once);
//   all      +1 the player takes all its targets first, −1 the opponent does, 0
//            nobody (--tries random sets: 2 to 5 targets of the player, 0 to 2 of
//            the opponent; each side's targets are walls for the other).
//   keys     key pieces (game/key_rules.h): a side whose key piece can no longer move
//            loses, the side that moved winning when one move blocks one of each; +1 the
//            player wins, −1 it loses, 0 a draw. --tries random choices of one of the
//            --keys kinds:
//              defend  a key piece of the player (one with room), to hold for N turns:
//                      N is the LARGEST limit the player still holds (one more and the best
//                      defence fails), up to --max-turns (holding that long: dropped);
//              hunt    a key piece of the opponent, to shut in within N turns: N is the
//                      SMALLEST limit within which the player succeeds (up to --max-turns);
//              race    one key piece each, no limit: the first to shut in the other's wins.
//            --lone (defend, hunt): the other pieces of the side with the key piece are shut in
//            from the start (the free squares around them become holes): 4 against 1.
// --order: the targets are numbered, 1, 2, ... for each side's (with --owners, for
// each group: the player's, the opponent's, nobody's): a side takes its numbered
// targets in order, the next ones being walls until then (game/target_rules.h).
// --owners (collect, first): each target is the player's, the opponent's or nobody's,
// at random. The moves, the end of the game and the solver all follow the walls.
// A candidate keeps the position only if exactly ONE move reaches the best value
// V ≥ 1 (the puzzle: "win by V", "take V more targets", "be first on a target",
// "take all one's targets first").
//
// What makes it interesting, measured:
//   rank      the key move's rank for a naive player (one ply, mobility; for
//             the targets: taking one now, threatening one next): 1 = the
//             obvious move, larger = a surprise; every move ranked before it fails
//             (the traps). Positions below --min-rank are dropped.
//   precise   along the main line (key move, the solver's best reply, ...), the
//             player's turns (up to 4) where the key move is again the only one
//             to keep V: the puzzle asks for that many exact moves.
//   in        first: the fewest player moves to force a landing (a small search
//             up to 5 moves; 0 = not found within 5).
//   score     3·precise + min(rank − 1, 8) (+ 2·in for first): the sort key.
// --block (first): the key move must cut the way of at least one enemy piece that
// threatened to land on a target within two of its moves (--block-shut: shut it in,
// no move left), and the target must then be reached, along the main line, by
// ANOTHER piece of the player: block first, then race.
// --scenes (with --block): block-then-race scenes built square by square (make_scene).
// --random: the positions come from random games (random moves from the start until the
// number of free squares is in --free), not from GAMES: many more of them, of every shape.
// --retro K: start from the goal and go back. Each game position drawn (its free squares in
// --free: take positions near the end, e.g. 8-14) is the END of a line; --walks W times,
// up to K plies are taken back at random (un-moves: a piece goes back along a free line to
// a hole, which was its starting square), and the position reached is examined as above.
// The puzzle then has K more free squares than the position drawn.
// The best --n of each goal are written to DIR/gen_<goal>_<k>.json, the format of
// app/assets/puzzles (opponent: the exact solver; the text lists the metrics and
// the key move, to be rewritten), and a summary line each on stdout.
#include "game.h"
#include "endgame_solver.h"
#include "target_rules.h"
#include "key_rules.h"
#include "magic.h"
#include "zobrist.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using std::string, std::vector;
namespace fs = std::filesystem;

enum Goal { POINTS, COLLECT, FIRST, ALL, KEYS };
static const int NB_GOALS = 5;
static const char* GOAL_NAME[] = {"points", "collect", "first", "all", "keys"};
static const char* GOAL_FR[] = {"points", "collecte", "premi\xC3\xA8re cible", "toutes ses cibles", "pi\xC3\xA8" "ces cl\xC3\xA9" "s"};   // in the puzzle's name
enum KeysKind { DEFEND, HUNT, RACE };
static const char* KEYS_KIND_NAME[] = {"defend", "hunt", "race"};

struct Candidate {
    Yolah pos;          // the puzzle's position: the bonuses as its scores
    int goal = POINTS;
    uint64_t targets = 0;
    TargetRules walls;  // the targets with their owners and numbers (none: plain targets)
    KeyState keys;      // keys: the key pieces, the limit in plies (−1: none)
    int kind = 0;       // keys: DEFEND, HUNT or RACE
    int value = 0;      // V: the best value, reached by the key move only
    int second = 0;     // the best value of the other moves
    Move key = Move::none();
    int nb_moves = 0, rank = 0, precise = 0, in = 0, score = 0;
    size_t game = 0;    // the game it comes from (one puzzle per game and goal)
};

static string sq_name(int sq) { return {char('a' + sq % 8), char('1' + sq / 8)}; }
static string move_name(Move m) { return m == Move::none() ? "passe" : sq_name(m.from_sq()) + "-" + sq_name(m.to_sq()); }
static bool on(uint64_t bb, int sq) { return bb >> sq & 1; }
static bool hits(Move m, uint64_t targets) { return m != Move::none() && on(targets, m.to_sq()); }

// The walls of a target puzzle (game/target_rules.h: targets of one side, numbered
// targets): the legal moves and the end of the game follow them. Without owners or
// numbers (TargetRules::active() false), the game's own.
static void legal(const Yolah& y, const TargetRules& w, Yolah::MoveList& l) { if (w.active()) w.moves(y, l); else y.moves(l); }
static void legal(const Yolah& y, uint8_t side, const TargetRules& w, Yolah::MoveList& l) { if (w.active()) w.moves(y, side, l); else y.moves(side, l); }
static bool over(const Yolah& y, const TargetRules& w) { return w.active() ? w.over(y) : y.game_over(); }
// all: does move m of the side to move take the last of its targets (its own and those
// of nobody), having taken them all itself (dead: bit side set when a target of nobody
// was taken by its opponent)?
static bool finishes_all(const Yolah& y, const TargetRules& w, uint8_t dead, Move m) {
    if (!hits(m, w.targets)) return false;
    const int me = y.current_player();
    return !(dead >> me & 1) && (w.eligible(me) & y.free_squares() & ~(uint64_t(1) << m.to_sq())) == 0;
}
// all: the dead flags after move m of the side to move (a target of nobody taken).
static uint8_t dead_after(const Yolah& y, const TargetRules& w, uint8_t dead, Move m) {
    const int me = y.current_player();
    if (hits(m, w.targets) && !on(w.only[me], m.to_sq())) dead |= uint8_t(1 << (1 - me));
    return dead;
}

// Does move m of the side to move end the game at once, and with what value for it: first, a
// target (+1); all, its last target (+1); keys, a key piece blocked or the limit (ks: the key
// pieces before m).
static bool ends_now(const Yolah& y, int goal, const TargetRules& w, uint8_t dead, const KeyState& ks, Move m, int& v) {
    v = 1;
    if (goal == FIRST) return hits(m, w.targets);
    if (goal == ALL) return finishes_all(y, w, dead, m);
    if (goal != KEYS) return false;
    Yolah c = y;
    c.play(m);
    return ks.after(y.current_player(), m).ends(c, y.current_player(), v);
}
// keys: the room of a side, the fewest free squares around one of its key pieces (8: none).
static int key_room(const Yolah& y, const KeyState& ks, int side) {
    int r = 8;
    for (uint64_t b = ks.pieces[side]; b; b &= b - 1) r = std::min(r, std::popcount(shift_all_directions(b & -b) & y.free_squares()));
    return r;
}

static int nb_moves_of(const Yolah& y, uint8_t player, const TargetRules& w) {
    Yolah::MoveList l;
    legal(y, player, w, l);
    return l.size() == 1 && l[0] == Move::none() ? 0 : int(l.size());
}
static bool can_hit(const Yolah& y, uint8_t player, uint64_t targets, const TargetRules& w) {
    Yolah::MoveList l;
    legal(y, player, w, l);
    for (const Move m : l)
        if (hits(m, targets)) return true;
    return false;
}

// Every move of the side to move and its exact value for the goal, from the side
// to move's view; acc = what it has already gained (collect: targets taken,
// its own − the opponent's; all: dead, the flags of TargetsTaken in the app). ok = false:
// a solve hit the node budget.
struct MoveValues {
    vector<Move> moves, replies;
    vector<int> values;
    bool ok = true;
};
static MoveValues move_values(EndgameSolver& s, const Yolah& y, int goal, const TargetRules& w, int acc, uint8_t dead = 0, const KeyState& ks = {}) {
    const uint64_t targets = w.targets;
    MoveValues r;
    Yolah::MoveList l;
    legal(y, w, l);
    for (const Move m : l) {
        const bool hit = goal != POINTS && hits(m, targets);
        r.moves.push_back(m);
        if (int v; ends_now(y, goal, w, dead, ks, m, v)) { r.values.push_back(v); r.replies.push_back(Move::none()); continue; }
        Yolah c = y;
        c.play(m);
        const int gained = acc + (goal == COLLECT && hit);
        if (over(c, w)) {
            const auto [b, w] = c.score();
            const int me = y.current_player();
            r.values.push_back(goal == POINTS ? (me == Yolah::BLACK ? b - w : w - b) : goal == COLLECT ? gained : 0);
            r.replies.push_back(Move::none());
            continue;
        }
        const int current = goal == COLLECT ? -gained : 0;   // for the opponent, who moves in c
        const KeyState ka = ks.after(y.current_player(), m);
        const EndgameSolver::Result res = goal == POINTS ? s.solve(c, false) : s.solve(c, false, nullptr, &current, goal == ALL ? dead_after(y, w, dead, m) : 0, &ka);
        r.ok &= res.complete;
        r.values.push_back(-res.value);
        r.replies.push_back(res.move);
    }
    return r;
}

// first: can the side to move force a landing on a target within d of its moves?
static bool first_within(const Yolah& y, const TargetRules& w, int d, uint64_t& budget) {
    const uint64_t targets = w.targets;
    if (budget == 0 || over(y, w)) return false;
    budget--;
    const uint8_t me = y.current_player(), opp = Yolah::other_player(me);
    Yolah::MoveList l;
    legal(y, w, l);
    for (const Move m : l)
        if (hits(m, targets)) return true;
    if (d <= 1) return false;
    for (const Move m : l) {
        Yolah c = y;
        c.play(m);
        if (over(c, w)) continue;
        if (can_hit(c, opp, targets, w)) continue;            // the opponent lands first
        Yolah::MoveList rl;
        legal(c, w, rl);
        bool all = true;
        for (const Move rm : rl) {
            Yolah g = c;
            g.play(rm);
            if (!first_within(g, w, d - 1, budget)) { all = false; break; }
        }
        if (all) return true;
    }
    return false;
}

// The naive player's preference for a move (larger = played first).
// all: taking one of its targets now, then threatening the next one.
static int naive(const Yolah& y, Move m, int goal, const TargetRules& w, const KeyState& ks = {}) {
    const uint64_t targets = w.targets;
    const uint8_t me = y.current_player(), opp = Yolah::other_player(me);
    Yolah c = y;
    c.play(m);
    int h = nb_moves_of(c, me, w) - nb_moves_of(c, opp, w);
    if (goal == COLLECT) h += 100 * hits(m, targets);
    if (goal == FIRST) h += 100 * can_hit(c, me, targets, w) - 100 * can_hit(c, opp, targets, w);
    if (goal == ALL) h += 100 * hits(m, w.eligible(me)) + 50 * can_hit(c, me, w.eligible(me), w);
    if (goal == KEYS) {   // keys: a win at once first, then the room of the key pieces (ours − theirs)
        int v;
        if (ends_now(y, goal, w, 0, ks, m, v)) h += 1000 * v;
        const KeyState a = ks.after(me, m);
        h += 10 * (key_room(c, a, me) - key_room(c, a, opp));
    }
    return h;
}

// The positions one ply before y: the side that just moved (not the side to move; passes
// are not taken back) had a piece on t that came from a hole f on a queen line, every
// square between them free. Taking it back: f holds the piece again, t is free, that
// side's score is one less (it must be positive), the ply one less.
static std::atomic<int> nb_bad_pred{0};   // predecessors whose move does not give the position back (a bug if any)
static vector<Yolah> predecessors(const Yolah& y) {
    vector<Yolah> out;
    const uint8_t mover = Yolah::other_player(y.current_player());
    const auto [b, w] = y.score();
    if ((mover == Yolah::BLACK ? b : w) == 0 || y.nb_plies() == 0) return out;
    const uint64_t holes = y.empty_bitboard(), free = y.free_squares();
    static const int DIR[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (uint64_t pcs = y.bitboard(mover); pcs; pcs &= pcs - 1) {
        const int t = std::countr_zero(pcs);
        for (const auto& d : DIR) {
            int f = t % 8 + d[0], rk = t / 8 + d[1];
            while (f >= 0 && f < 8 && rk >= 0 && rk < 8 && on(free, rk * 8 + f)) f += d[0], rk += d[1];
            if (f < 0 || f > 7 || rk < 0 || rk > 7 || !on(holes, rk * 8 + f)) continue;   // the ray ends on a piece or the edge
            const uint64_t from = uint64_t(1) << (rk * 8 + f), to = uint64_t(1) << t;
            uint64_t nb = y.bitboard(Yolah::BLACK), nw = y.bitboard(Yolah::WHITE);
            (mover == Yolah::BLACK ? nb : nw) ^= from | to;
            Yolah p;
            p.set_state(nb, nw, holes & ~from, uint16_t(b - (mover == Yolah::BLACK)), uint16_t(w - (mover == Yolah::WHITE)), uint16_t(y.nb_plies() - 1));
            Yolah c = p;                                   // checked: the move f → t from p gives y back
            c.play(Move(Square(rk * 8 + f), Square(t)));
            if (c.bitboard(Yolah::BLACK) != y.bitboard(Yolah::BLACK) || c.bitboard(Yolah::WHITE) != y.bitboard(Yolah::WHITE) ||
                c.empty_bitboard() != y.empty_bitboard() || c.score() != y.score() || c.current_player() != y.current_player()) {
                nb_bad_pred++;
                continue;
            }
            out.push_back(p);
        }
    }
    return out;
}

// --scenes: a block-then-race scene built square by square (then checked like any position):
// a target T; an enemy piece E reaching it in two moves, E → M → T; a square X on that way;
// a piece B of the player one move from X; a racer R of the player three moves from T on a
// way that avoids X; the other pieces (2 of the player, 3 of the opponent) at random; a few
// more free squares at random (extra), holes everywhere else. The player is to move.
static bool make_scene(std::mt19937_64& rng, int extra, Yolah& out) {
    static const int DIR[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    auto in = [](int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; };
    // a straight leg from sq in direction d over n squares: the squares passed, the last one included
    auto leg = [&](int sq, int d, int n, vector<int>& path) {
        int f = sq % 8, r = sq / 8;
        for (int i = 0; i < n; i++) {
            f += DIR[d][0], r += DIR[d][1];
            if (!in(f, r)) return -1;
            path.push_back(r * 8 + f);
        }
        return r * 8 + f;
    };
    for (int attempt = 0; attempt < 200; attempt++) {
        uint64_t free = 0, used = 0;
        const int T = int(rng() % 64);
        free |= uint64_t(1) << T;
        // the enemy's way, walked back from T: T ← M ← E
        vector<int> pe;
        const int d1 = int(rng() % 8), M = leg(T, d1, 1 + int(rng() % 3), pe);
        if (M < 0) continue;
        int d2 = int(rng() % 8);
        if (d2 == d1 || d2 == (d1 ^ 1)) continue;
        const int E = leg(M, d2, 1 + int(rng() % 3), pe);
        if (E < 0) continue;
        pe.pop_back();                                            // E is a piece, not a free square
        for (int q : pe) free |= uint64_t(1) << q;
        // the block square X: on the enemy's way, not T
        const int X = pe[rng() % pe.size()];
        // the blocker B, one straight move from X
        vector<int> pb;
        const int B = leg(X, int(rng() % 8), 1 + int(rng() % 3), pb);
        if (B < 0 || B == E || B == T || (on(free, B) && B != X)) continue;
        pb.pop_back();
        bool clash = false;
        for (int q : pb) { if (q == E || q == T) clash = true; free |= uint64_t(1) << q; }
        if (clash) continue;
        // the racer R, three legs from T, not through X or B
        vector<int> pr;
        int at = T;
        for (int k = 0; k < 3 && at >= 0; k++) {
            int d = int(rng() % 8);
            at = leg(at, d, 1 + int(rng() % 3), pr);
        }
        if (at < 0) continue;
        const int R = at;
        pr.pop_back();
        for (int q : pr) if (q == X || q == B || q == E) clash = true;
        if (clash || R == X || R == B || R == E || R == T) continue;
        for (int q : pr) free |= uint64_t(1) << q;
        free &= ~((uint64_t(1) << R) | (uint64_t(1) << B) | (uint64_t(1) << E));
        used = (uint64_t(1) << R) | (uint64_t(1) << B) | (uint64_t(1) << E);
        // the other pieces and the extra free squares, at random on what is left
        vector<int> rest;
        for (int q = 0; q < 64; q++) if (!on(free | used, q)) rest.push_back(q);
        if (rest.size() < 5 + size_t(extra)) continue;
        std::shuffle(rest.begin(), rest.end(), rng);
        uint64_t mine = (uint64_t(1) << R) | (uint64_t(1) << B), theirs = uint64_t(1) << E;
        mine |= (uint64_t(1) << rest[0]) | (uint64_t(1) << rest[1]);
        theirs |= (uint64_t(1) << rest[2]) | (uint64_t(1) << rest[3]) | (uint64_t(1) << rest[4]);
        for (int i = 0; i < extra; i++) free |= uint64_t(1) << rest[5 + i];
        const uint64_t holes = ~(free | mine | theirs);
        const bool black = rng() & 1;                              // the player's colour
        const int nb_holes = std::popcount(holes);
        const uint16_t ply = uint16_t(nb_holes + ((nb_holes & 1) != (black ? 0 : 1)));   // parity: the player to move
        out.set_state(black ? mine : theirs, black ? theirs : mine, holes, 0, 0, ply);
        if (out.game_over()) continue;
        return true;
    }
    return false;
}

// The moves of the piece on square sq (its owner's moves from sq).
static int piece_moves(const Yolah& y, int sq) {
    const uint8_t owner = on(y.bitboard(Yolah::BLACK), sq) ? Yolah::BLACK : Yolah::WHITE;
    Yolah::MoveList l;
    y.moves(owner, l);
    int n = 0;
    for (const Move m : l)
        if (m != Move::none() && m.from_sq() == sq) n++;
    return n;
}
// Can the piece on sq land on a target within two of its own moves (the board otherwise unchanged)?
static bool threatens(const Yolah& y0, int sq, uint64_t targets) {
    const uint8_t owner = on(y0.bitboard(Yolah::BLACK), sq) ? Yolah::BLACK : Yolah::WHITE;
    Yolah y = y0;                                         // the owner to move: its moves can be played
    if (y.current_player() != owner) {
        const auto [b, w] = y0.score();
        y.set_state(y0.bitboard(Yolah::BLACK), y0.bitboard(Yolah::WHITE), y0.empty_bitboard(), b, w, uint16_t(y0.nb_plies() + 1));
    }
    Yolah::MoveList l;
    y.moves(owner, l);
    for (const Move m : l) {
        if (m == Move::none() || m.from_sq() != sq) continue;
        if (hits(m, targets)) return true;
        Yolah c = y;
        c.play(m);
        Yolah::MoveList l2;
        c.moves(owner, l2);
        for (const Move m2 : l2)
            if (m2 != Move::none() && m2.from_sq() == m.to_sq() && hits(m2, targets)) return true;
    }
    return false;
}
static bool block_shut = false;   // --block-shut: the threatening piece must be shut in (no move left), not only cut off
static bool block_same = false;   // --block-same: the blocking piece may be the one that races afterwards
// The fewest moves for the piece on sq, moving alone, to land on a target (the squares it
// leaves become holes); max + 1 when not within max.
static int moves_to_target(const Yolah& y, int sq, uint64_t targets, int max) {
    vector<std::pair<uint64_t, int>> frontier{{y.empty_bitboard(), sq}};
    const uint64_t pieces = y.bitboard(Yolah::BLACK) | y.bitboard(Yolah::WHITE);
    static const int DIR[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    for (int d = 1; d <= max; d++) {
        vector<std::pair<uint64_t, int>> next;
        for (const auto& [holes, s] : frontier) {
            const uint64_t blocked = holes | (pieces & ~(uint64_t(1) << sq));
            for (const auto& dir : DIR) {
                int f = s % 8 + dir[0], r = s / 8 + dir[1];
                while (f >= 0 && f < 8 && r >= 0 && r < 8 && !on(blocked, r * 8 + f) && r * 8 + f != sq) {
                    const int t = r * 8 + f;
                    if (on(targets, t)) return d;
                    if (next.size() < 20000) next.push_back({holes | (uint64_t(1) << s), t});
                    f += dir[0], r += dir[1];
                }
            }
        }
        frontier.swap(next);
    }
    return max + 1;
}
// --block: the key move shuts in a threatening enemy piece, and another piece lands.
static std::mutex debug_mu;
static std::atomic<int> nb_scenes{0}, nb_sq_tested{0}, nb_race_lost{0};   // --block: target squares that set up a block-then-race scene
static std::atomic<int> nb_keyed{0}, nb_cut{0}, nb_shut{0}, nb_other{0}, why_only_blocker{0}, why_faster_blocker{0}, why_opp{0}, why_incomplete{0}, why_long{0};
static bool block_then_race(EndgameSolver& s, const Yolah& y, Move key, uint64_t targets) {
    const uint8_t me = y.current_player(), opp = Yolah::other_player(me);
    Yolah after = y;
    after.play(key);
    bool shut = false, cut = false;
    nb_keyed++;
    for (uint64_t b = y.bitboard(opp); b; b &= b - 1) {
        const int sq = std::countr_zero(b);
        if (!threatens(y, sq, targets)) continue;
        if (!threatens(after, sq, targets)) cut = true;                       // its way to the targets is cut
        if (piece_moves(y, sq) > 0 && piece_moves(after, sq) == 0) shut = true;   // shut in
    }
    nb_cut += cut;
    nb_shut += shut;
    if (!(block_shut ? shut : cut)) return false;
    // The main line until a landing: the opponent's best move (the solver's); for the
    // player, a winning move of another piece than the blocker (one landing at once
    // first): the blocker stays where it blocks, another piece races. Then the blocker
    // must not be a faster racer: its fewest moves to a target (on the board after the
    // key move, alone) must be more than the racer's moves.
    TargetRules plain;   // (--block: plain targets, no walls)
    plain.targets = targets;
    const int blocker = key.to_sq();
    const int blocker_dist = moves_to_target(after, blocker, targets, 4);
    int my_moves = 0;
    Yolah p = after;
    for (int ply = 0; ply < 40 && !p.game_over(); ply++) {
        Move m;
        if (p.current_player() == me) {
            const MoveValues mv = move_values(s, p, FIRST, plain, 0);
            if (!mv.ok) { why_incomplete++; return false; }
            int pick = -1;
            for (size_t i = 0; i < mv.moves.size(); i++) {
                const Move c = mv.moves[i];
                if (mv.values[i] < 1 || c == Move::none() || (!block_same && int(c.from_sq()) == blocker)) continue;
                if (pick < 0 || (hits(c, targets) && !hits(mv.moves[pick], targets))) pick = int(i);
            }
            if (pick < 0) {   // only the blocker's moves win
                if (why_only_blocker++ < 3 && std::getenv("PG_DEBUG")) {
                    std::lock_guard lk(debug_mu);
                    std::printf("DEBUG key %s blocker %s target", move_name(key).c_str(), sq_name(blocker).c_str());
                    for (int t = 0; t < 64; t++) if (on(targets, t)) std::printf(" %s", sq_name(t).c_str());
                    std::printf(" | start:\n");
                    for (int r = 7; r >= 0; r--) { std::printf("   "); for (int f = 0; f < 8; f++) { const int q = r * 8 + f; std::printf("%c", on(y.bitboard(Yolah::BLACK), q) ? 'B' : on(y.bitboard(Yolah::WHITE), q) ? 'W' : on(y.empty_bitboard(), q) ? '#' : on(targets, q) ? '*' : '.'); } std::printf("\n"); }
                    std::printf("   %s to move; at the failing turn (ply %d) winning moves:", y.current_player() == Yolah::BLACK ? "black" : "white", ply);
                    for (size_t i = 0; i < mv.moves.size(); i++) if (mv.values[i] >= 1) std::printf(" %s", move_name(mv.moves[i]).c_str());
                    std::printf("\n");
                }
                return false;
            }
            m = mv.moves[pick];
            my_moves++;
        } else {
            const EndgameSolver::Result r = s.solve(p, false);
            if (!r.complete) { why_incomplete++; return false; }
            m = r.move;
        }
        if (hits(m, targets)) {
            if (p.current_player() != me) { why_opp++; return false; }
            if (!block_same && blocker_dist <= my_moves) { why_faster_blocker++; return false; }
            nb_other++;
            return true;
        }
        p.play(m);
    }
    why_long++;
    return false;
}

// The candidate of position y for a goal and its targets, if it has exactly one key move.
static bool block_mode = false;
static bool examine(EndgameSolver& s, const Yolah& y, int goal, const TargetRules& w, int min_rank, Candidate& out, const KeyState& ks0 = {}) {
    const uint64_t targets = w.targets;
    const MoveValues mv = move_values(s, y, goal, w, 0, 0, ks0);
    if (!mv.ok || mv.moves.size() < 2) return false;
    const int n = int(mv.moves.size());
    const int best = *std::max_element(mv.values.begin(), mv.values.end());
    if (best < 1 || std::count(mv.values.begin(), mv.values.end(), best) != 1) return false;
    const int k = int(std::find(mv.values.begin(), mv.values.end(), best) - mv.values.begin());
    int second = -1000;
    for (int i = 0; i < n; i++)
        if (i != k) second = std::max(second, mv.values[i]);
    // The naive rank: 1 + the moves it prefers to the key move (ties count against it).
    const int hk = naive(y, mv.moves[k], goal, w, ks0);
    int rank = 1;
    for (int i = 0; i < n; i++)
        if (i != k && naive(y, mv.moves[i], goal, w, ks0) >= hk) rank++;
    if (rank < min_rank) return false;
    if (block_mode && goal == FIRST && !w.active() && !block_then_race(s, y, mv.moves[k], targets)) return false;
    // Precise moves along the main line.
    int precise = 1;
    {
        const uint8_t me = y.current_player();
        Yolah p = y;
        int acc = 0;
        uint8_t dead = 0;
        KeyState ks = ks0;
        Move m = mv.moves[k], reply = mv.replies[k];
        for (int turn = 1; turn < 4; turn++) {
            int v;
            if (ends_now(p, goal, w, dead, ks, m, v)) break;
            acc += goal == COLLECT && hits(m, targets);
            dead = dead_after(p, w, dead, m);
            ks = ks.after(p.current_player(), m);
            p.play(m);
            if (over(p, w)) break;
            if (ends_now(p, goal, w, dead, ks, reply, v)) break;
            acc -= goal == COLLECT && hits(reply, targets);
            dead = dead_after(p, w, dead, reply);
            ks = ks.after(p.current_player(), reply);
            p.play(reply);
            if (over(p, w) || p.current_player() != me) break;
            const MoveValues next = move_values(s, p, goal, w, acc, dead, ks);
            if (!next.ok || next.moves.size() < 2) break;
            int keep = 0, idx = 0;
            for (size_t i = 0; i < next.moves.size(); i++)
                if (next.values[i] >= best) keep++, idx = int(i);
            if (keep != 1) break;
            precise++;
            m = next.moves[idx];
            reply = next.replies[idx];
        }
    }
    int in = 0;
    if (goal == FIRST)
        for (int d = 1; d <= 5 && !in; d++) {
            uint64_t budget = 20'000'000;
            if (first_within(y, w, d, budget)) in = d;
        }
    out.pos = y;
    out.goal = goal;
    out.targets = targets;
    out.walls = w;
    out.keys = ks0;
    out.value = best;
    out.second = second;
    out.key = mv.moves[k];
    out.nb_moves = n;
    out.rank = rank;
    out.precise = precise;
    out.in = in;
    // (keys with a limit: the turns, a longer defence or hunt being a deeper puzzle)
    out.score = 3 * precise + std::min(rank - 1, 8) + (goal == FIRST ? 2 * in : 0) + (goal == KEYS && ks0.left > 0 ? ks0.left / 2 : 0);
    return true;
}

static string json_escape(const string& s) {
    string o;
    for (char c : s) o += c == '"' ? string("\\\"") : c == '\\' ? string("\\\\") : string(1, c);
    return o;
}

static void write_puzzle(const Candidate& c, const string& path, int k) {
    const Yolah& y = c.pos;
    const auto [b, w] = y.score();
    const int me = y.current_player();
    const string side = me == Yolah::BLACK ? "black" : "white";
    std::ostringstream text;
    text << "Coup cl\xC3\xA9 : " << move_name(c.key) << " \xC2\xB7 rang na\xC3\xAF" "f " << c.rank << "/" << c.nb_moves
         << " \xC2\xB7 " << c.precise << " coup(s) pr\xC3\xA9" "cis";
    if (c.goal == FIRST) text << " \xC2\xB7 " << (c.in ? "cible forc\xC3\xA9" "e en " + std::to_string(c.in) + " coup(s)" : string("cible forc\xC3\xA9" "e en plus de 5 coups"));
    else if (c.goal == KEYS) text << " \xC2\xB7 " << (c.kind == DEFEND ? "d\xC3\xA9" "fense" : c.kind == HUNT ? "chasse" : "course")
                                  << (c.keys.left > 0 ? " en " + std::to_string(c.keys.left / 2) + " tour(s)" : string());
    else if (c.goal != ALL) text << " \xC2\xB7 meilleur autre coup : " << c.second;
    std::ofstream f(path);
    f << "{\n  \"name\": \"G\xC3\xA9n\xC3\xA9r\xC3\xA9 " << GOAL_FR[c.goal] << " " << k << "\",\n";
    f << "  \"text\": \"" << json_escape(text.str()) << "\",\n  \"board\": [\n";
    for (int r = 7; r >= 0; r--) {
        f << "    \"";
        for (int file = 0; file < 8; file++) {
            const int sq = r * 8 + file;
            f << (on(y.bitboard(Yolah::BLACK), sq) ? 'B' : on(y.bitboard(Yolah::WHITE), sq) ? 'W' : on(y.empty_bitboard(), sq) ? '#' : '.');
        }
        f << "\"" << (r ? "," : "") << "\n";
    }
    f << "  ],\n  \"to move\": \"" << side << "\",\n  \"player\": \"" << side << "\",\n  \"opponent\": \"solver\",\n";
    f << "  \"margin\": " << c.value << ",\n  \"bonus black\": " << b << ",\n  \"bonus white\": " << w << ",\n";
    f << "  \"goal\": \"" << GOAL_NAME[c.goal] << "\",\n  \"targets\": [";
    bool first = true;
    for (int sq = 0; sq < 64; sq++)
        if (on(c.targets, sq)) f << (first ? "" : ", ") << "\"" << sq_name(sq) << "\"", first = false;
    f << "],\n";
    if (c.walls.only[0] | c.walls.only[1]) {   // {"c3": "black"}: the targets of one side
        f << "  \"target owners\": {";
        first = true;
        for (int sq = 0; sq < 64; sq++)
            for (int sd : {Yolah::BLACK, Yolah::WHITE})
                if (on(c.walls.only[sd] & c.targets, sq)) f << (first ? "" : ", ") << "\"" << sq_name(sq) << "\": \"" << (sd == Yolah::BLACK ? "black" : "white") << "\"", first = false;
        f << "},\n";
    }
    if (c.goal == KEYS) {   // the key pieces and the limit in turns (0: none)
        f << "  \"key pieces\": [";
        first = true;
        for (int sq = 0; sq < 64; sq++)
            if (on(c.keys.pieces[0] | c.keys.pieces[1], sq)) f << (first ? "" : ", ") << "\"" << sq_name(sq) << "\"", first = false;
        f << "],\n  \"turns\": " << (c.keys.left > 0 ? c.keys.left / 2 : 0) << ",\n";
    }
    bool numbered = false;
    for (int sq = 0; sq < 64; sq++) numbered |= on(c.targets, sq) && c.walls.order[sq];
    if (numbered) {   // {"c3": 1}: the numbers
        f << "  \"target order\": {";
        first = true;
        for (int sq = 0; sq < 64; sq++)
            if (on(c.targets, sq) && c.walls.order[sq]) f << (first ? "" : ", ") << "\"" << sq_name(sq) << "\": " << int(c.walls.order[sq]), first = false;
        f << "},\n";
    }
    f << "  \"time index\": 1,\n  \"end on win\": -1,\n  \"end on loss\": -1,\n"
         "  \"stop when blocked\": true,\n  \"stop when ai blocked\": true,\n  \"goal text\": \"\",\n  \"hide goal\": false,\n"
         "  \"theme\": \"\",\n  \"hole style\": \"pit\",\n  \"sprite black\": \"\",\n  \"sprite white\": \"\",\n"
         "  \"background\": \"\",\n  \"tiles\": {},\n  \"decor\": []\n}\n";
}

// keys: one try on position y (the player to move) for a kind of key-piece puzzle. The key
// pieces drawn at random among those with room (at least 2 free squares around), then the
// limit: defend, the largest number of turns the player still holds (one more and it fails);
// hunt, the smallest within which it shuts the opponent's key piece in; race, none. Then the
// position is examined like the other goals (a single key move). Found: added to `out`.
static bool keys_lone = false;   // --lone
static bool keys_try(const Yolah& y0, int kind, int max_turns, uint64_t node_limit, int min_rank, std::mt19937_64& r, size_t game,
                     std::mutex& mu, vector<Candidate>& out) {
    Yolah y = y0;
    const int me = y.current_player(), them = 1 - me;
    auto pick = [&](int side) -> uint64_t {   // a random piece of `side` with room
        vector<int> ok;
        for (uint64_t b = y.bitboard(uint8_t(side)); b; b &= b - 1)
            if (std::popcount(shift_all_directions(b & -b) & y.free_squares()) >= 2) ok.push_back(std::countr_zero(b));
        return ok.empty() ? 0 : uint64_t(1) << ok[r() % ok.size()];
    };
    KeyState ks;
    if (kind != HUNT) ks.pieces[me] = pick(me);
    if (kind != DEFEND) ks.pieces[them] = pick(them);
    if ((kind != HUNT && !ks.pieces[me]) || (kind != DEFEND && !ks.pieces[them])) return false;
    if (keys_lone && kind != RACE) {   // the other pieces of the key's side shut in: their free neighbours become holes
        const int side = kind == DEFEND ? me : them;
        const uint64_t key = ks.pieces[side];
        uint64_t holes = y.empty_bitboard();
        for (uint64_t b = y.bitboard(uint8_t(side)) & ~key; b; b &= b - 1) holes |= shift_all_directions(b & -b) & y.free_squares();
        holes &= ~(y.bitboard(Yolah::BLACK) | y.bitboard(Yolah::WHITE));
        const auto [sb, sw] = y.score();
        y.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), holes, sb, sw, y.nb_plies());
        if (std::popcount(shift_all_directions(key) & y.free_squares()) < 2 || y.game_over()) return false;
    }
    EndgameSolver::Options opt;
    opt.pass_rule = false;
    opt.tt_bits = 20;
    opt.goal = EndgameGoal::Keys;
    EndgameSolver s(opt);
    s.set_node_limit(node_limit);
    if (kind != RACE) {
        // the value for the player with a limit of n turns (> 0: the player gets its way)
        auto value = [&](int n, bool& ok) {
            KeyState k = ks;
            k.left = 2 * n;
            const EndgameSolver::Result res = s.solve(y, true, nullptr, nullptr, 0, &k);
            ok = res.complete;
            return res.value;
        };
        int n = 0;
        bool ok = true;
        if (kind == DEFEND) {   // holds n turns, not n + 1
            while (n < max_turns && ok && value(n + 1, ok) > 0) n++;
            if (!ok || n == 0 || n == max_turns) return false;
        } else {                // shuts it in within n turns, not n − 1
            for (n = 1; n <= max_turns && ok && value(n, ok) <= 0; n++) {}
            if (!ok || n > max_turns) return false;
        }
        ks.left = 2 * n;
    }
    Candidate c;
    if (!examine(s, y, KEYS, TargetRules{}, min_rank, c, ks)) return false;
    c.kind = kind;
    c.game = game;
    std::lock_guard lk(mu);
    out.push_back(c);
    return true;
}

int main(int argc, char* argv[]) {
    magic::init();
    zobrist::init();
    vector<string> inputs;
    string out_dir = "app/assets/puzzles";
    vector<int> goals = {POINTS, COLLECT, FIRST};
    int free_lo = 10, free_hi = 20, tries = 6, n_out = 20, min_rank = 2, retro = 0, walks = 8;
    bool random_games = false;   // --random: positions of random games instead of real ones (no GAMES needed)
    bool scenes = false;         // --scenes: block-then-race scenes built square by square (no GAMES needed)
    bool order = false;          // --order: numbered targets (each side takes its own in order)
    bool owners = false;         // --owners (collect, first): targets of one side (walls for the other)
    vector<int> keys_kinds = {DEFEND, HUNT, RACE};   // --keys: the kinds of key-piece puzzles
    int max_turns = 10;          // --max-turns: the longest limit tried (keys)
    size_t nb_positions = 600;
    uint64_t node_limit = 30'000'000, seed = 1;
    int threads = std::max(1u, std::thread::hardware_concurrency() - 2);
    for (int i = 1; i < argc; i++) {
        const string a = argv[i];
        auto val = [&] { if (i + 1 >= argc) { std::cerr << a << ": value missing\n"; std::exit(1); } return string(argv[++i]); };
        if (a == "--out") out_dir = val();
        else if (a == "--goals") {
            goals.clear();
            std::stringstream ss(val());
            for (string t; std::getline(ss, t, ',');)
                for (int g = 0; g < NB_GOALS; g++)
                    if (t == GOAL_NAME[g]) goals.push_back(g);
        } else if (a == "--free") { const string v = val(); const auto d = v.find('-'); free_lo = std::stoi(v.substr(0, d)); free_hi = std::stoi(v.substr(d + 1)); }
        else if (a == "--positions") nb_positions = std::stoul(val());
        else if (a == "--tries") tries = std::stoi(val());
        else if (a == "--n") n_out = std::stoi(val());
        else if (a == "--threads") threads = std::stoi(val());
        else if (a == "--nodes") node_limit = std::stoull(val());
        else if (a == "--min-rank") min_rank = std::stoi(val());
        else if (a == "--seed") seed = std::stoull(val());
        else if (a == "--block") block_mode = true;
        else if (a == "--retro") retro = std::stoi(val());
        else if (a == "--random") random_games = true;
        else if (a == "--scenes") scenes = true;
        else if (a == "--walks") walks = std::stoi(val());
        else if (a == "--block-shut") block_mode = block_shut = true;
        else if (a == "--block-same") block_mode = block_same = true;
        else if (a == "--order") order = true;
        else if (a == "--owners") owners = true;
        else if (a == "--max-turns") max_turns = std::stoi(val());
        else if (a == "--lone") keys_lone = true;
        else if (a == "--keys") {
            keys_kinds.clear();
            std::stringstream ss(val());
            for (string t; std::getline(ss, t, ',');)
                for (int k = 0; k < 3; k++)
                    if (t == KEYS_KIND_NAME[k]) keys_kinds.push_back(k);
        }
        else if (a.rfind("--", 0) == 0) { std::cerr << "unknown option " << a << "\n"; return 1; }
        else inputs.push_back(a);
    }
    if (inputs.empty() && !random_games && !scenes) {
        std::cerr << "usage: puzzle_gen GAMES... [--out DIR] [--goals points,collect,first,all,keys] [--free 10-20] [--positions N]\n"
                     "       [--tries T] [--n N] [--threads T] [--nodes N] [--min-rank R] [--seed S] [--order] [--owners]\n"
                     "       [--keys defend,hunt,race] [--max-turns 10] [--lone]\n";
        return 1;
    }
    // The games (record: nb moves, nb random moves, (from, to) per move, black score, white score).
    vector<string> files;
    for (const string& in : inputs)
        if (fs::is_directory(in)) { for (const auto& e : fs::directory_iterator(in)) if (e.is_regular_file()) files.push_back(e.path()); }
        else files.push_back(in);
    std::sort(files.begin(), files.end());
    std::mt19937_64 rng(seed);
    std::shuffle(files.begin(), files.end(), rng);
    vector<std::pair<size_t, Yolah>> jobs;   // (game number, position)
    size_t game_no = 0;
    for (const string& path : files) {
        std::ifstream f(path, std::ios::binary);
        vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (size_t i = 0; i + 1 < data.size() && jobs.size() < nb_positions;) {
            const int nb = data[i];
            if (i + 2 * nb + 4 > data.size()) break;
            // The plies whose position has a number of free squares in range.
            vector<Yolah> cands;
            Yolah y;
            for (int k = 0; k < nb && !y.game_over(); k++) {
                const int fr = std::popcount(y.free_squares());
                if (fr >= free_lo && fr <= free_hi) cands.push_back(y);
                y.play(Move(Square(data[i + 2 + 2 * k]), Square(data[i + 3 + 2 * k])));
            }
            if (!cands.empty()) {
                jobs.push_back({game_no, cands[rng() % cands.size()]});   // the real scores (--retro takes moves back from them)
            }
            game_no++;
            i += 2 * nb + 4;
        }
        if (jobs.size() >= nb_positions) break;
    }
    if (scenes)
        for (size_t k = 0; jobs.size() < nb_positions && k < 20 * nb_positions; k++) {
            Yolah y;
            const int extra = std::max(0, free_lo - 8) + int(rng() % (free_hi - free_lo + 1)) / 2;
            if (make_scene(rng, extra, y)) jobs.push_back({game_no++, y});
        }
    if (random_games) {   // random moves from the start until the number of free squares is in range
        for (size_t k = 0; jobs.size() < nb_positions && k < 50 * nb_positions; k++) {
            Yolah y;
            const int stop_at = free_lo + int(rng() % (free_hi - free_lo + 1));
            while (!y.game_over() && std::popcount(y.free_squares()) > stop_at) {
                Yolah::MoveList l;
                y.moves(l);
                y.play(l[rng() % l.size()]);
            }
            if (!y.game_over() && std::popcount(y.free_squares()) >= free_lo) jobs.push_back({game_no++, y});
        }
    }
    std::printf("%zu positions (%d to %d free squares) from %zu games\n", jobs.size(), free_lo, free_hi, game_no);

    vector<vector<Candidate>> found(NB_GOALS);
    std::mutex mu;
    std::atomic<size_t> next{0}, done{0};
    auto worker = [&](int t) {
        std::mt19937_64 r(seed * 1000003 + t);
        for (size_t j; (j = next++) < jobs.size();) {
            const auto& [g, y0] = jobs[j];
            // The positions to examine: the one drawn, or (--retro) walks back from it.
            vector<Yolah> starts;
            if (retro == 0) starts.push_back(y0);
            else
                for (int wk = 0; wk < walks; wk++) {
                    Yolah p = y0;
                    const int k = 1 + int(r() % retro);
                    bool ok = true;
                    for (int i = 0; i < k && ok; i++) {
                        const vector<Yolah> pred = predecessors(p);
                        if (pred.empty()) ok = false;
                        else p = pred[r() % pred.size()];
                    }
                    if (ok && !p.game_over()) starts.push_back(p);
                }
            for (Yolah y : starts) {
                {   // the scores become the bonuses, the smaller one set to 0
                    const auto [b, w] = y.score();
                    const uint16_t m = std::min(b, w);
                    y.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard(), uint16_t(b - m), uint16_t(w - m), y.nb_plies());
                }
            bool found_any = false;
            for (int goal : goals) {
                const int nb_tries = goal == POINTS ? 1 : tries;
                for (int tr = 0; tr < nb_tries; tr++) {
                    uint64_t targets = 0;
                    TargetRules w;
                    if (goal == KEYS) {
                        if (keys_kinds.empty()) break;
                        if (keys_try(y, keys_kinds[r() % keys_kinds.size()], max_turns, node_limit, min_rank, r, g, mu, found[KEYS])) { found_any = true; break; }
                        continue;
                    }
                    if (goal == ALL) {
                        // the player's targets (2 to 5) and the opponent's (0 to 2), each side's
                        // a wall for the other; with --order, each side's numbered 1, 2, ... (its
                        // squares are drawn at random, so their order is too)
                        vector<int> free;
                        for (int sq = 0; sq < 64; sq++)
                            if (on(y.free_squares(), sq)) free.push_back(sq);
                        std::shuffle(free.begin(), free.end(), r);
                        const int kp = 2 + int(r() % 4), ko = int(r() % 3);
                        if (kp + ko + 2 > int(free.size())) continue;
                        const uint8_t me = y.current_player();
                        for (int i = 0; i < kp + ko; i++) {
                            const int side = i < kp ? me : Yolah::other_player(me);
                            targets |= uint64_t(1) << free[i];
                            w.only[side] |= uint64_t(1) << free[i];
                            if (order) w.order[free[i]] = uint8_t(i < kp ? i + 1 : i - kp + 1);
                        }
                    } else if (goal != POINTS) {
                        vector<int> free;
                        for (int sq = 0; sq < 64; sq++)
                            if (on(y.free_squares(), sq)) free.push_back(sq);
                        std::shuffle(free.begin(), free.end(), r);
                        const int k = goal == COLLECT ? 2 + int(r() % 4) : 1 + int(r() % 3);
                        if (goal == FIRST && block_mode) {
                            // a race the player loses unless it blocks. The player moves first, so
                            // its racer (d moves) beats the fastest enemy piece (e moves) when d ≤ e:
                            // a block is needed only when d > e, and it costs a move, so after it
                            // every enemy piece must need at least d + 1 moves; the blocking piece
                            // (another one) must itself be slower than the racer from its new
                            // square, or it would simply race. Distances: a piece moving alone,
                            // the squares it leaves becoming holes; the solver checks the rest.
                            const uint8_t me = y.current_player(), them = Yolah::other_player(me);
                            Yolah::MoveList mine;
                            y.moves(me, mine);
                            for (int t : free) {
                                const uint64_t T = uint64_t(1) << t;
                                int dm = 9, de = 9, racer = -1;
                                for (uint64_t b = y.bitboard(me); b; b &= b - 1) {
                                    const int q = std::countr_zero(b), d = moves_to_target(y, q, T, 4);
                                    if (d < dm) dm = d, racer = q;
                                }
                                for (uint64_t b = y.bitboard(them); b; b &= b - 1) de = std::min(de, moves_to_target(y, std::countr_zero(b), T, 4));
                                nb_sq_tested++;
                                if (de < 2 || dm <= de || dm > 4) continue;
                                nb_race_lost++;
                                bool block = false;
                                for (const Move bm : mine) {
                                    if (bm == Move::none() || int(bm.from_sq()) == racer || bm.to_sq() == t) continue;
                                    Yolah a2 = y;
                                    a2.play(bm);
                                    int dm2 = moves_to_target(a2, racer, T, 4);    // our fastest piece after the block
                                    const int db = moves_to_target(a2, bm.to_sq(), T, 4);
                                    if (block_same) dm2 = std::min(dm2, db);
                                    else if (dm2 != dm || db <= dm) continue;     // the blocker must not be a racer
                                    int de2 = 9;
                                    for (uint64_t b = a2.bitboard(them); b; b &= b - 1) de2 = std::min(de2, moves_to_target(a2, std::countr_zero(b), T, dm2 + 1));
                                    if (de2 >= dm2 + 1) { block = true; break; }
                                }
                                if (block) { targets = T; nb_scenes++; break; }
                            }
                            if (!targets) break;   // no such square in this position
                        } else
                        for (int i = 0; i < k && i < int(free.size()); i++) targets |= uint64_t(1) << free[i];
                        if ((owners || order) && !(goal == FIRST && block_mode)) {
                            // --owners: each target the player's, the opponent's or nobody's, at
                            // random; --order: numbered 1, 2, ... within each of these groups
                            int count[3] = {0, 0, 0};
                            const uint8_t me = y.current_player();
                            for (int i = 0; i < k && i < int(free.size()); i++) {
                                const int g = owners ? int(r() % 3) : 2;   // 0 the player's, 1 the opponent's, 2 nobody's
                                if (g < 2) w.only[g == 0 ? me : Yolah::other_player(me)] |= uint64_t(1) << free[i];
                                if (order) w.order[free[i]] = uint8_t(++count[g]);
                            }
                        }
                        // first: no target reachable at once, by either side
                        w.targets = targets;
                        if (goal == FIRST && (can_hit(y, y.current_player(), targets, w) || can_hit(y, Yolah::other_player(y.current_player()), targets, w))) continue;
                    }
                    w.targets = targets;
                    EndgameSolver::Options opt;
                    opt.pass_rule = false;
                    opt.regions = true;
                    opt.tt_bits = 20;
                    opt.goal = goal == COLLECT ? EndgameGoal::Collect : goal == FIRST ? EndgameGoal::First : goal == ALL ? EndgameGoal::All : EndgameGoal::Points;
                    opt.targets = targets;
                    opt.only[0] = w.only[0];
                    opt.only[1] = w.only[1];
                    for (int sq = 0; sq < 64; sq++) opt.order[size_t(sq)] = w.order[sq];
                    EndgameSolver s(opt);
                    s.set_node_limit(node_limit);
                    Candidate c;
                    if (examine(s, y, goal, w, min_rank, c)) {
                        c.game = g;
                        std::lock_guard lk(mu);
                        found[goal].push_back(c);
                        found_any = true;
                        break;   // one candidate per position and goal
                    }
                }
            }
            if (found_any) break;   // --retro: one walk of a game is enough
            }
            const size_t d = ++done;
            if (d % 50 == 0) {
                std::lock_guard lk(mu);
                std::printf("  %zu / %zu positions: %zu points, %zu collect, %zu first, %zu all, %zu keys\n", d, jobs.size(), found[0].size(), found[1].size(), found[2].size(), found[3].size(), found[4].size());
                std::fflush(stdout);
            }
        }
    };
    vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(worker, t);
    for (auto& t : pool) t.join();

    if (retro) std::printf("retro: %d predecessors rejected by the check (expected 0)\n", nb_bad_pred.load());
    if (block_mode) std::printf("block: %d target squares tested, %d where the player loses the plain race, %d scenes (a block makes it won, geometrically)\n", nb_sq_tested.load(), nb_race_lost.load(), nb_scenes.load());
    if (block_mode)
        std::printf("block: %d unique key moves, %d cut a threatening piece's way, %d shut one in, %d then won by the race (by another piece, unless --block-same)\n",
                    nb_keyed.load(), nb_cut.load(), nb_shut.load(), nb_other.load());
    if (block_mode)
        std::printf("  rejected lines: only the blocker wins %d, the blocker is the faster racer %d, the opponent lands %d, solver budget %d, no landing in 40 plies %d\n",
                    why_only_blocker.load(), why_faster_blocker.load(), why_opp.load(), why_incomplete.load(), why_long.load());
    fs::create_directories(out_dir);
    for (int goal : goals) {
        auto& v = found[goal];
        std::stable_sort(v.begin(), v.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
        std::printf("%s: %zu candidates, best %d written\n", GOAL_NAME[goal], v.size(), std::min<int>(n_out, int(v.size())));
        for (int k = 0; k < n_out && k < int(v.size()); k++) {
            const Candidate& c = v[k];
            const string path = out_dir + "/gen_" + GOAL_NAME[goal] + "_" + (k < 9 ? "0" : "") + std::to_string(k + 1) + ".json";
            write_puzzle(c, path, k + 1);
            std::printf("  %s  score %2d  V %d (other %d)  key %s  rank %d/%d  precise %d%s  %d free\n", fs::path(path).filename().c_str(),
                        c.score, c.value, c.second, move_name(c.key).c_str(), c.rank, c.nb_moves, c.precise,
                        goal == FIRST ? (" in " + std::to_string(c.in)).c_str() : "", std::popcount(c.pos.free_squares()));
        }
    }
}
