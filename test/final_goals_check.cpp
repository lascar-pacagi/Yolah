// final_goals_check — doc/final_goals.cpp is the same code as player/endgame_solver.cpp for
// the goals with targets (Collect, First, All) and with kings (Keys).
//
// On random positions, for each goal (targets with or without owners and numbers, kings of
// one side or of both, with or without a limit), compares:
//   • final_goals::Solver and EndgameSolver with ONE thread: same values, same moves, same
//     node counts, for the exact value and a null window, the same two solvers going on from
//     question to question (their tables and memories are kept);
//   • final_goals::Solver and a plain negamax that applies the rules of the application
//     (TargetRules, KeyState): same exact values, and its move reaches the value;
//   • the rules themselves: walls, moves, blocked sides, ends of the kings;
//   • final_goals::verify and the plain negamax: verdict and key moves;
//   • the two solvers alone on bigger positions: both sides moving, and a labyrinth for a
//     single piece (All, numbered targets).
// Built by test/final_goals_check.sh. Prints the counts and the mismatches.
#include "endgame_solver.h"
#include "final_goals.h"
#include "key_rules.h"
#include "magic.h"
#include "target_rules.h"
#include "zobrist.h"
#include <algorithm>
#include <cstdio>
#include <random>

using final_goals::Goal;

// The application's rules, and the state of a game.
struct Rules {
    Goal goal;
    TargetRules t;
};
struct State {
    uint8_t dead = 0;
    KeyState keys;
};

static int brute(const Rules& r, const Yolah& y, const State& s);

// The value of move m for the side to move: what it gives now, and what follows.
static int brute_move(const Rules& r, const Yolah& y, const State& s, Move m) {
    const int us = y.current_player();
    const uint64_t to = m != Move::none() ? uint64_t(1) << m.to_sq() : 0;
    const bool hit = r.goal != Goal::Kings && (r.t.targets & to);
    Yolah c = y;
    c.play(m);
    State n = s;
    if (r.goal == Goal::First && hit) return 1;
    if (r.goal == Goal::All && hit) {
        if (!(s.dead >> us & 1) && !(r.t.eligible(us) & c.free_squares())) return 1;
        if (!(r.t.only[us] & to)) n.dead |= uint8_t(1 << (1 - us));
    }
    if (r.goal == Goal::Kings) {
        n.keys = s.keys.after(us, m);
        int v;
        if (n.keys.ends(c, us, v)) return v;
    }
    return (r.goal == Goal::Collect && hit) - brute(r, c, n);
}
static int brute(const Rules& r, const Yolah& y, const State& s) {
    if (r.t.over(y)) return 0;
    Yolah::MoveList ms;
    r.t.moves(y, ms);
    int best = -1000;
    for (Move m : ms) best = std::max(best, brute_move(r, y, s, m));
    return best;
}

int main(int argc, char* argv[]) {
    magic::init();
    zobrist::init();
    const int count = argc > 1 ? std::atoi(argv[1]) : 1000;
    std::mt19937_64 rng(argc > 2 ? std::atoi(argv[2]) : 17);

    // nb and nw pieces, nf free squares, one time out of two (or always: compact) on a 5 × 5 part
    // of the board first.
    auto random_position = [&](int nb, int nw, int nf, bool compact) {
        const int f0 = int(rng() % 4), r0 = int(rng() % 4);
        std::vector<int> in, sq;
        for (int s = 0; s < 64; s++) {
            const int f = s % 8, r = s / 8;
            (compact && f >= f0 && f < f0 + 5 && r >= r0 && r < r0 + 5 ? in : sq).push_back(s);
        }
        std::shuffle(in.begin(), in.end(), rng);
        std::shuffle(sq.begin(), sq.end(), rng);
        sq.insert(sq.begin(), in.begin(), in.end());
        uint64_t b = 0, w = 0, f = 0;
        size_t i = 0;
        for (int k = 0; k < nb; k++) b |= 1ULL << sq[i++];
        for (int k = 0; k < nw; k++) w |= 1ULL << sq[i++];
        for (int k = 0; k < nf; k++) f |= 1ULL << sq[i++];
        Yolah y;
        y.set_state(b, w, ~(b | w | f), 0, 0, uint16_t(rng() % 2));
        return y;
    };
    // nt targets on free squares. style 0: of nobody, no number; 1: owners; 2: numbers; 3: both.
    auto random_targets = [&](TargetRules& t, uint64_t free, int nt, int style) {
        t = TargetRules{};
        nt = std::min(nt, std::popcount(free));
        while (std::popcount(t.targets) < nt) t.targets |= free & (1ULL << (rng() % 64));
        for (uint64_t b = t.targets; b; b &= b - 1) {
            const int s = std::countr_zero(b);
            if (style & 1) if (const int o = int(rng() % 3); o < 2) t.only[o] |= 1ULL << s;
            if (style & 2) t.order[s] = uint8_t(rng() % 5);   // 0: none
        }
    };
    auto random_kings = [&](KeyState& k, const Yolah& y) {
        k = KeyState{};
        const int who = 1 + int(rng() % 3);
        for (int side : {0, 1}) {
            if (!(who >> side & 1)) continue;
            const uint64_t p = y.bitboard(uint8_t(side));
            const int n = 1 + int(rng() % 2);
            while (std::popcount(k.pieces[side]) < std::min(n, std::popcount(p))) k.pieces[side] |= p & (1ULL << (rng() % 64));
        }
        k.left = rng() % 3 ? int(rng() % 8) : -1;
    };
    struct Pair {   // the two solvers, set for the same goal and targets
        EndgameSolver ref;
        final_goals::Solver doc;
    };
    auto make_walls = [](const TargetRules& t) {
        final_goals::Walls w;
        w.targets = t.targets;
        for (int side : {0, 1}) w.only[side] = t.only[side];
        std::copy(t.order, t.order + 64, w.order);
        return w;
    };
    auto make_kings = [](const KeyState& k) {
        final_goals::Kings g;
        for (int side : {0, 1}) g.pieces[side] = k.pieces[side];
        g.left = k.left;
        return g;
    };
    auto make_pair = [&](const Rules& r, int bits) {
        EndgameSolver::Options o;
        o.pass_rule = false;
        o.regions = true;
        o.tt_bits = bits;
        o.goal = r.goal == Goal::Collect ? EndgameGoal::Collect : r.goal == Goal::First ? EndgameGoal::First : r.goal == Goal::All ? EndgameGoal::All : EndgameGoal::Keys;
        o.targets = r.t.targets;
        for (int side : {0, 1}) o.only[side] = r.t.only[side];
        std::copy(r.t.order, r.t.order + 64, o.order.begin());
        final_goals::Options d;
        d.goal = r.goal;
        d.walls = make_walls(r.t);
        d.tt_bits = bits;
        return std::unique_ptr<Pair>(new Pair{EndgameSolver(o), final_goals::Solver(d)});
    };
    uint64_t total_nodes = 0;
    // The same question to both: the exact value (at_least = nullptr), or "≥ *at_least?".
    auto same = [&](Pair& p, const Yolah& y, const State& s, const int* at_least, final_goals::Solver::Result& r) {
        const int zero = 0;
        const auto a = p.ref.solve(y, false, nullptr, &zero, s.dead, &s.keys, at_least);
        const final_goals::State fs{s.dead, make_kings(s.keys)};
        r = at_least ? p.doc.solve(y, fs, *at_least - 1, *at_least) : p.doc.solve(y, fs, -127, 127);
        total_nodes += r.nodes;
        const bool ok = a.complete && r.complete && a.value == r.value && a.move == r.move && a.nodes == r.nodes;
        if (!ok) std::printf("ref/doc mismatch: value %d/%d nodes %llu/%llu move %d\n", a.value, r.value, (unsigned long long)a.nodes, (unsigned long long)r.nodes, a.move == r.move);
        return ok;
    };

    int bad_total = 0;
    const char* names[] = {"Collect", "First", "All", "Kings"};
    for (const Goal goal : {Goal::Collect, Goal::First, Goal::All, Goal::Kings}) {
        int done = 0, bad_ref = 0, bad_brute = 0, bad_move = 0, bad_rules = 0, bad_verify = 0, wins = 0;
        while (done < count) {
            const Yolah y = random_position(1 + int(rng() % 4), 1 + int(rng() % 4), 4 + int(rng() % 6), rng() % 2);
            Rules r{goal, {}};
            State s;
            if (goal == Goal::Kings) random_kings(s.keys, y);
            else random_targets(r.t, y.free_squares(), 1 + int(rng() % 4), int(rng() % 4));
            if (goal == Goal::All) s.dead = rng() % 4 ? 0 : uint8_t(rng() % 4);
            if (r.t.over(y)) continue;
            done++;
            const int us = y.current_player();
            // the rules
            {
                const final_goals::Walls w = make_walls(r.t);
                const uint64_t free = y.free_squares();
                bool ok = w.any() == r.t.active() && w.over(y) == r.t.over(y);
                for (int side : {0, 1}) {
                    Yolah::MoveList a, b;
                    w.moves(y, side, a);
                    r.t.moves(y, side, b);
                    ok = ok && w.closed(free, side) == r.t.walls(free, side) && w.blocked(y, side) == r.t.blocked(y, side) && std::equal(a.begin(), a.end(), b.begin(), b.end());
                }
                if (goal == Goal::Kings) {
                    Yolah::MoveList ms;
                    y.moves(ms);
                    for (Move m : ms) {
                        Yolah c = y;
                        c.play(m);
                        const KeyState k = s.keys.after(us, m);
                        const final_goals::Kings g = make_kings(s.keys).after(us, m);
                        int va = 0, vb = 0;
                        ok = ok && k.hash() == g.hash() && k.ends(c, us, va) == g.ends(c.free_squares(), us, vb) && va == vb;
                    }
                }
                bad_rules += !ok;
            }
            const bool at_the_limit = goal == Goal::Kings && s.keys.left == 0;
            const int truth = at_the_limit ? s.keys.at_limit(us) : brute(r, y, s);
            wins += truth > 0;
            // the solvers: two null windows, the exact value, then one move further
            auto p = make_pair(r, done % 4 ? 14 : 4);
            final_goals::Solver::Result res, res2;
            bool ok = true;
            for (const int t : {1, 0}) {
                ok = same(*p, y, s, &t, res2) && ok;
                if ((res2.value >= t) != (truth >= t)) bad_brute++;
            }
            ok = same(*p, y, s, nullptr, res) && ok;
            bad_ref += !ok;
            if (res.value != truth && bad_brute++ < 5) std::printf("%s: brute mismatch: %d vs %d\n", names[int(goal)], res.value, truth);
            if (!at_the_limit && brute_move(r, y, s, res.move) != truth && bad_move++ < 5) std::printf("%s: the move does not reach the value\n", names[int(goal)]);
            // verify, from the start of a puzzle: nobody dead, a limit that is not reached
            if (done % 10 == 0 && !at_the_limit) {
                State s0 = s;
                s0.dead = 0;
                final_goals::Puzzle z;
                z.start = y;
                z.human = int(rng() % 2);
                z.goal = goal;
                z.margin = goal == Goal::Collect ? int(rng() % 3) : 1;
                z.walls = make_walls(r.t);
                z.kings = make_kings(s0.keys);
                const auto c = final_goals::verify(z);
                const int lead = (us == z.human ? 1 : -1) * brute(r, y, s0);
                bool good = c.verdict == (lead >= z.margin ? final_goals::Verdict::Feasible : final_goals::Verdict::Impossible);
                good = good && c.keys_counted == (lead >= z.margin && us == z.human);
                if (c.keys_counted) {
                    Yolah::MoveList ms;
                    r.t.moves(y, ms);
                    std::vector<Move> keys;
                    for (Move m : ms) if (brute_move(r, y, s0, m) >= z.margin) keys.push_back(m);
                    good = good && c.keys == keys && c.nb_moves == int(ms.size());
                }
                if (!good && bad_verify++ < 5) std::printf("%s: verify mismatch\n", names[int(goal)]);
            }
        }
        // bigger positions: the two solvers alone
        int bad_big = 0;
        const int big = std::max(20, count / 5);
        for (int n = 0; n < big; n++) {
            const bool labyrinth = goal == Goal::All && n % 2;
            const Yolah y = labyrinth ? random_position(1, 1, 24 + int(rng() % 12), false)
                                      : random_position(1 + int(rng() % 3), 1 + int(rng() % 3), 11 + int(rng() % 4), true);
            Rules r{goal, {}};
            State s;
            if (goal == Goal::Kings) random_kings(s.keys, y);
            else if (!labyrinth) random_targets(r.t, y.free_squares(), 3 + int(rng() % 4), int(rng() % 4));
            else {   // every target to one side, numbered
                random_targets(r.t, y.free_squares(), 4 + int(rng() % 5), 0);
                r.t.only[rng() % 2] = r.t.targets;
                for (uint64_t b = r.t.targets; b; b &= b - 1) r.t.order[std::countr_zero(b)] = uint8_t(1 + rng() % 5);
            }
            if (r.t.over(y)) continue;
            auto p = make_pair(r, 16);
            final_goals::Solver::Result res;
            const int one = 1;
            bool ok = same(*p, y, s, &one, res);
            if (!labyrinth) ok = same(*p, y, s, nullptr, res) && ok;
            bad_big += !ok;
        }
        std::printf("%-8s %d positions (%d won): ref/doc mismatches %d, brute %d, moves %d, rules %d, verify %d; %d bigger positions: ref/doc %d\n",
                    names[int(goal)], done, wins, bad_ref, bad_brute, bad_move, bad_rules, bad_verify, big, bad_big);
        std::fflush(stdout);
        bad_total += bad_ref + bad_brute + bad_move + bad_rules + bad_verify + bad_big;
    }
    std::printf("%llu nodes compared\n", (unsigned long long)total_nodes);
    return bad_total != 0;
}
