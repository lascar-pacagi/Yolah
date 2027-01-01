// final_solver_player_check — doc/final_solver_player.cpp plays like player/solver_player.cpp.
//
// On random positions, for each goal (points with random scores; targets with or without
// owners and numbers; kings of one side or of both, with or without a limit), compares:
//   • the commented player and SolverPlayer with ONE thread: the same move and the same info(),
//     with the proof (the same two players going on for a few plies, their tables kept), and
//     without it ("max free" 0), with and without a fallback player;
//   • the move played and a plain negamax that applies the rules of the application: it reaches
//     the best value, and no other best move has a better note (the share of mistakes among the
//     replies, a target, mobility); goal "kings", lost: no other move holds longer;
//   • the stops: a time of 1 µs, and request_stop from another thread on a position out of
//     reach; both players give a legal move, soon.
// Built by test/final_solver_player_check.sh. Prints the counts and the mismatches.
#include "final_solver_player.h"
#include "magic.h"
#include "solver_player.h"
#include "zobrist.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

using final_solver_player::Goal;

// The fallback of both players: a move of the plain game, chosen from the position alone; it
// knows nothing of the walls. SolverPlayer asks Player::create for it: defined here, so that
// the check needs no other player of the project.
struct PlainPlayer : Player {
    Move play(Yolah y) override {
        Yolah::MoveList ms;
        y.moves(ms);
        return ms[size_t(zobrist::hash(y) % ms.size())];
    }
    json config() override { return {}; }
};
std::unique_ptr<Player> Player::create(const json&) { return std::make_unique<PlainPlayer>(); }

// The application's rules, and the state of a game.
struct Rules {
    Goal goal;
    TargetRules t;
};
struct GameState {
    uint8_t dead = 0;
    KeyState keys;
};

// Plays m: the state after it, whether the goal's rule ends the game (its value v for the mover).
static bool step(const Rules& r, const Yolah& y, const GameState& s, Move m, Yolah& c, GameState& n, int& v) {
    const int us = y.current_player();
    const uint64_t to = m != Move::none() ? uint64_t(1) << m.to_sq() : 0;
    const bool hit = r.t.targets & to;
    c = y;
    c.play(m);
    n = s;
    v = 1;
    if (r.goal == Goal::First && hit) return true;
    if (r.goal == Goal::All && hit) {
        if (!(s.dead >> us & 1) && !(r.t.eligible(us) & c.free_squares())) return true;
        if (!(r.t.only[us] & to)) n.dead |= uint8_t(1 << (1 - us));
    }
    if (r.goal == Goal::Kings) {
        n.keys = s.keys.after(us, m);
        return n.keys.ends(c, us, v);
    }
    return false;
}
// The remaining value of y for the side to move, and of a move.
static int brute(const Rules& r, const Yolah& y, const GameState& s);
static int brute_move(const Rules& r, const Yolah& y, const GameState& s, Move m) {
    Yolah c;
    GameState n;
    int v;
    if (step(r, y, s, m, c, n, v)) return v;
    const bool hit = m != Move::none() && (r.t.targets >> m.to_sq() & 1);
    const int gain = r.goal == Goal::Points ? m != Move::none() : r.goal == Goal::Collect && hit;
    return gain - brute(r, c, n);
}
static int brute(const Rules& r, const Yolah& y, const GameState& s) {
    if (r.t.over(y)) return 0;
    Yolah::MoveList ms;
    r.t.moves(y, ms);
    int best = -1000;
    for (Move m : ms) best = std::max(best, brute_move(r, y, s, m));
    return best;
}
// Kings: the plies `loser` holds before the end when it plays to last and the other to be quick
// (only on positions `loser` loses). A line that loser does not lose counts 1000.
static int brute_delay(const Rules& r, const Yolah& y, const GameState& s, int loser) {
    const int us = y.current_player();
    Yolah::MoveList ms;
    r.t.moves(y, ms);
    int best = us == loser ? -1 : 1000;
    for (Move m : ms) {
        Yolah c;
        GameState n;
        int v;
        const int d = step(r, y, s, m, c, n, v) ? ((us == loser ? v : -v) < 0 ? 1 : 1000) : r.t.over(c) ? 1000 : 1 + brute_delay(r, c, n, loser);
        best = us == loser ? std::max(best, d) : std::min(best, d);
    }
    return best;
}

int main(int argc, char* argv[]) {
    magic::init();
    zobrist::init();
    const int count = argc > 1 ? std::atoi(argv[1]) : 400;
    std::mt19937_64 rng(argc > 2 ? std::atoi(argv[2]) : 17);

    // nb and nw pieces, nf free squares, one time out of two on a 5 × 5 part of the board first.
    auto random_position = [&](int nb, int nw, int nf, bool scores) {
        const bool compact = rng() % 2;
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
        y.set_state(b, w, ~(b | w | f), scores ? uint16_t(rng() % 7) : 0, scores ? uint16_t(rng() % 7) : 0, uint16_t(rng() % 2));
        return y;
    };
    auto random_targets = [&](TargetRules& t, uint64_t free, int nt, int style) {   // style 1: owners, 2: numbers
        t = TargetRules{};
        nt = std::min(nt, std::popcount(free));
        while (std::popcount(t.targets) < nt) t.targets |= free & (1ULL << (rng() % 64));
        for (uint64_t b = t.targets; b; b &= b - 1) {
            const int s = std::countr_zero(b);
            if (style & 1) if (const int o = int(rng() % 3); o < 2) t.only[o] |= 1ULL << s;
            if (style & 2) t.order[s] = uint8_t(rng() % 5);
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
        k.left = rng() % 3 ? 1 + int(rng() % 8) : -1;
    };

    struct Pair {
        std::unique_ptr<SolverPlayer> ref;
        std::unique_ptr<final_solver_player::SolverPlayer> doc;
    };
    const char* goal_names[] = {"points", "collect", "first", "all", "keys"};
    auto make_pair = [&](const Rules& r, uint64_t microseconds, int max_free, bool fallback) {
        json j = {{"name", "SolverPlayer"}, {"microseconds", microseconds}, {"max free", max_free}, {"tt bits", 14}, {"nb threads", 1}, {"goal", goal_names[int(r.goal)]}};
        if (r.t.targets) {
            j["targets"] = std::to_string(r.t.targets);
            j["only black"] = std::to_string(r.t.only[0]);
            j["only white"] = std::to_string(r.t.only[1]);
            j["order"] = std::vector<int>(r.t.order, r.t.order + 64);
        }
        if (fallback) j["fallback"] = json::object();
        final_solver_player::Config c;
        c.microseconds = microseconds;
        c.max_free = max_free;
        c.tt_bits = 14;
        c.goal = r.goal;
        c.walls.targets = r.t.targets;
        for (int side : {0, 1}) c.walls.only[side] = r.t.only[side];
        std::copy(r.t.order, r.t.order + 64, c.walls.order);
        if (fallback) c.fallback = std::make_shared<PlainPlayer>();
        return Pair{std::make_unique<SolverPlayer>(j), std::make_unique<final_solver_player::SolverPlayer>(c)};
    };
    auto set_state = [](Pair& p, const GameState& s) {
        p.ref->set_state(s.dead, s.keys);
        final_solver_player::State d;
        d.dead = s.dead;
        for (int side : {0, 1}) d.kings.pieces[side] = s.keys.pieces[side];
        d.kings.left = s.keys.left;
        p.doc->set_state(d);
    };
    auto legal = [](const Rules& r, const Yolah& y, Move m) {
        Yolah::MoveList ms;
        r.t.moves(y, ms);
        return std::find(ms.begin(), ms.end(), m) != ms.end();
    };

    constexpr uint64_t LONG = 600'000'000;   // no proof of the check is ever cut by the clock
    int bad_total = 0;
    for (const Goal goal : {Goal::Points, Goal::Collect, Goal::First, Goal::All, Goal::Kings}) {
        int moves_played = 0, chosen = 0, lost = 0, bad_same = 0, bad_value = 0, bad_note = 0, bad_delay = 0, bad_guess = 0, bad_stop = 0;
        for (int n = 0; n < count;) {
            Rules r{goal, {}};
            GameState s;
            Yolah y = random_position(1 + int(rng() % 3), 1 + int(rng() % 3), 5 + int(rng() % 4), goal == Goal::Points);
            if (goal == Goal::Kings) random_kings(s.keys, y);
            else if (goal != Goal::Points) random_targets(r.t, y.free_squares(), 1 + int(rng() % 4), int(rng() % 4));
            if (r.t.over(y)) continue;
            n++;
            // without a proof
            for (const bool fallback : {false, true}) {
                Pair p = make_pair(r, LONG, 0, fallback);
                set_state(p, s);
                const Move a = p.ref->play(y), b = p.doc->play(y);
                if ((a != b || p.ref->info() != p.doc->info() || !legal(r, y, b)) && bad_guess++ < 3)
                    std::printf("%s, no proof: %s / %s\n", goal_names[int(goal)], p.ref->info().c_str(), p.doc->info().c_str());
            }
            // with the proof, a few plies in a row
            Pair p = make_pair(r, LONG, 36, false);
            for (int ply = 0; ply < 4 && !r.t.over(y); ply++) {
                const int us = y.current_player();
                set_state(p, s);
                const Move a = p.ref->play(y), b = p.doc->play(y);
                moves_played++;
                if ((a != b || p.ref->info() != p.doc->info()) && bad_same++ < 3)
                    std::printf("%s: %s / %s\n", goal_names[int(goal)], p.ref->info().c_str(), p.doc->info().c_str());
                chosen += p.doc->info().find("hardest") != std::string::npos;
                // the plain negamax: the value reached, then the note
                Yolah::MoveList ms;
                r.t.moves(y, ms);
                int best = -1000;
                std::vector<int> value;
                for (Move m : ms) best = std::max(best, value.emplace_back(brute_move(r, y, s, m)));
                auto note = [&](Move m) {
                    Yolah c;
                    GameState st;
                    int v, good = 0;
                    long share = 0;
                    const bool ended = step(r, y, s, m, c, st, v);
                    if (ended && v > 0) return 1000000000L;
                    if (!ended && !r.t.over(c)) {
                        Yolah::MoveList replies;
                        r.t.moves(c, replies);
                        const int top = brute(r, c, st);
                        for (Move h : replies) good += brute_move(r, c, st, h) == top;
                        share = 10000000L * (long(replies.size()) - good) / long(replies.size());
                    }
                    Yolah::MoveList mine, theirs;
                    r.t.moves(c, us, mine);
                    r.t.moves(c, 1 - us, theirs);
                    const bool hit = m != Move::none() && (r.t.targets >> m.to_sq() & 1);
                    return share + 1000L * hit + long(mine.size()) - long(theirs.size());
                };
                const auto it = std::find(ms.begin(), ms.end(), b);
                if (it == ms.end() || value[size_t(it - ms.begin())] != best) bad_value++;
                else if (ms.size() > 1) {
                    const bool kings_lost = goal == Goal::Kings && best < 0 && s.keys.pieces[us];
                    lost += best < 0;
                    std::vector<int> delay(ms.size(), 0);
                    if (kings_lost) for (size_t i = 0; i < ms.size(); i++) {
                        Yolah c;
                        GameState st;
                        int v;
                        delay[i] = step(r, y, s, ms[i], c, st, v) ? 0 : brute_delay(r, c, st, us);
                    }
                    const int held = delay[size_t(it - ms.begin())];
                    bad_delay += held != *std::max_element(delay.begin(), delay.end());
                    for (size_t i = 0; i < ms.size(); i++)
                        if (value[i] == best && delay[i] == held && note(ms[i]) > note(b)) { bad_note++; break; }
                }
                Yolah c;
                GameState st;
                int v;
                if (step(r, y, s, b, c, st, v)) break;
                y = c;
                s = st;
            }
        }
        // the stops
        for (int n = 0; n < 6; n++) {
            Rules r{goal, {}};
            GameState s;
            const Yolah y = random_position(4, 4, 50, false);
            if (goal == Goal::Kings) { random_kings(s.keys, y); s.keys.left = -1; }
            else if (goal != Goal::Points) random_targets(r.t, y.free_squares(), 8, 3);
            if (r.t.over(y)) continue;
            const bool from_outside = n % 2;
            Pair p = make_pair(r, from_outside ? LONG : 1, 64, true);
            set_state(p, s);
            const auto t0 = std::chrono::steady_clock::now();
            std::thread stopper([&] {
                if (!from_outside) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                p.doc->request_stop();
            });
            const Move m = p.doc->play(y);
            stopper.join();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if ((!legal(r, y, m) || sec > 2) && bad_stop++ < 3) std::printf("%s: stop: %.1f s, %s\n", goal_names[int(goal)], sec, p.doc->info().c_str());
        }
        std::printf("%-8s %d positions, %d moves with a proof (%d chosen among equals, %d lost): player/doc mismatches %d, below the best value %d, a better note %d, a longer defence %d; without a proof %d; stops %d\n",
                    goal_names[int(goal)], count, moves_played, chosen, lost, bad_same, bad_value, bad_note, bad_delay, bad_guess, bad_stop);
        std::fflush(stdout);
        bad_total += bad_same + bad_value + bad_note + bad_delay + bad_guess + bad_stop;
    }
    return bad_total != 0;
}
