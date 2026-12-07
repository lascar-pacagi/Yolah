#include "solver_player.h"
#include <bit>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <vector>
#include <mutex>
#include <thread>

namespace {
EndgameSolver::Options solver_options(const json& j) {
    EndgameSolver::Options o;
    o.pass_rule = false;
    o.tt_bits = j.value("tt bits", 22);
    o.threads = j.value("nb threads", 1);
    o.regions = j.value("regions", true);   // private regions as exact reserves (Points goal only)   // shared work (EndgameSolver::split); the app caps it to its cores
    // The app's target puzzles: "goal" collect / first, "targets" a 64-bit mask (a decimal string).
    const std::string goal = j.value("goal", std::string("points"));
    o.goal = goal == "collect" ? EndgameGoal::Collect : goal == "first" ? EndgameGoal::First : goal == "all" ? EndgameGoal::All : EndgameGoal::Points;
    auto mask = [&](const char* k) -> uint64_t {
        if (!j.contains(k)) return 0;
        return j[k].is_string() ? std::stoull(j[k].get<std::string>()) : j[k].get<uint64_t>();
    };
    o.targets = mask("targets");
    o.only[0] = mask("only black");
    o.only[1] = mask("only white");
    if (j.contains("order") && j["order"].is_array())
        for (size_t s = 0; s < 64 && s < j["order"].size(); s++) o.order[s] = uint8_t(j["order"][s].get<int>());
    return o;
}
}

SolverPlayer::SolverPlayer(const json& j)
    : cfg(j), microseconds(j.value("microseconds", uint64_t(5000000))), max_free(j.value("max free", 36)), options(solver_options(j)), solver(options) {
    if (j.contains("fallback") && j["fallback"].is_object()) {
        json f = j["fallback"];
        f["microseconds"] = microseconds;   // the same time per move as the solver's
        fallback = Player::create(f);
    }
    if (options.goal != EndgameGoal::Points) {
        rules.targets = options.targets;
        rules.only[0] = options.only[0] & options.targets;
        rules.only[1] = options.only[1] & options.targets;
        for (int s = 0; s < 64; s++) rules.order[s] = options.order[size_t(s)];
        walled = rules.active();
    }
}

// Goal "all": whether m takes the last target of the side to move (which can still finish),
// and the dead flags after m (a target of nobody: the opponent can no longer finish).
bool SolverPlayer::finishes(const Yolah& y, uint8_t d, Move m) const {
    if (options.goal != EndgameGoal::All || m == Move::none() || !(options.targets >> m.to_sq() & 1)) return false;
    const int us = y.current_player();
    return !(d >> us & 1) && (rules.eligible(us) & y.free_squares() & ~(uint64_t(1) << m.to_sq())) == 0;
}
uint8_t SolverPlayer::dead_after(const Yolah& y, uint8_t d, Move m) const {
    if (options.goal != EndgameGoal::All || m == Move::none() || !(options.targets >> m.to_sq() & 1)) return d;
    const int us = y.current_player();
    return rules.only[us] >> m.to_sq() & 1 ? d : uint8_t(d | (1 << (1 - us)));
}

// The value of move m for the side to move in y (the goal's: points, targets taken
// from now on, first landing, or all its targets first), by the solver; ok = false when
// it was stopped. d: the dead flags in y (goal "all").
int SolverPlayer::move_value(const Yolah& y, uint8_t d, Move m, const std::atomic_bool* stop, bool& ok) {
    const bool hit = m != Move::none() && (options.targets >> m.to_sq() & 1);
    if (options.goal == EndgameGoal::First && hit) return 1;
    if (finishes(y, d, m)) return 1;
    Yolah c = y;
    c.play(m);
    const int gain = options.goal == EndgameGoal::Collect && hit ? 1 : 0;
    if (over(c)) {
        if (options.goal != EndgameGoal::Points) return gain;
        const auto [b, w] = c.score();
        return y.current_player() == Yolah::BLACK ? int(b) - int(w) : int(w) - int(b);
    }
    const EndgameSolver::Result r = solver.solve(c, false, stop, nullptr, dead_after(y, d, m));
    ok = ok && r.complete;
    return gain - r.value;
}

// Among the moves that keep the best value (when several do, typically all of them in a
// lost position), the one that is hardest for the opponent: after it, the fewest replies
// keep the opponent's best value (the most traps); then a target taken now, then the
// most mobility against the opponent's. The value played stays the exact best one.
Move SolverPlayer::hardest(const Yolah& y, const Yolah::MoveList& moves, int best, Move found, const std::atomic_bool* stop) {
    std::vector<Move> equal;
    bool ok = true;
    for (Move m : moves) {
        if (move_value(y, dead, m, stop, ok) == best) equal.push_back(m);
        if (!ok) return found;   // out of time: the solver's own move
    }
    if (equal.size() < 2) return found;
    const uint8_t me = y.current_player(), opp = Yolah::other_player(me);
    Move pick = equal[0];
    long best_key = std::numeric_limits<long>::min();
    for (Move m : equal) {
        Yolah c = y;
        c.play(m);
        int good = 0;
        if (!over(c) && !(options.goal == EndgameGoal::First && m != Move::none() && (options.targets >> m.to_sq() & 1)) && !finishes(y, dead, m)) {
            Yolah::MoveList replies;
            gen_moves(c, replies);
            int opp_best = std::numeric_limits<int>::min();
            std::vector<int> vals;
            for (Move h : replies) {
                vals.push_back(move_value(c, dead_after(y, dead, m), h, stop, ok));
                if (!ok) return found;
                opp_best = std::max(opp_best, vals.back());
            }
            for (int v : vals) good += v == opp_best;
        }
        Yolah::MoveList a, b;
        gen_moves(c, me, a);
        gen_moves(c, opp, b);
        const bool hit = m != Move::none() && (options.targets >> m.to_sq() & 1);
        const long key = -1000000L * good + 1000L * (options.goal != EndgameGoal::Points && hit) + (long(a.size()) - long(b.size()));
        if (key > best_key) best_key = key, pick = m;
    }
    return pick;
}

Move SolverPlayer::play(Yolah yolah) {
    Yolah::MoveList moves;
    gen_moves(yolah, moves);
    if (moves.size() == 0) return Move::none();
    if (moves.size() == 1) { last = "only move"; return moves[0]; }
    if (std::popcount(yolah.free_squares()) <= max_free) {
        // The proof, stopped by a watchdog after `microseconds`.
        stop_proof = false;
        std::atomic_bool& stop = stop_proof;
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        std::thread watchdog([&] {
            std::unique_lock lk(m);
            if (!cv.wait_for(lk, std::chrono::microseconds(microseconds), [&] { return done; })) stop = true;
        });
        const EndgameSolver::Result r = solver.solve(yolah, false, &stop, nullptr, dead);
        Move chosen = r.move;
        if (r.complete && r.move != Move::none()) chosen = hardest(yolah, moves, r.value, r.move, &stop);
        {
            std::lock_guard lk(m);
            done = true;
        }
        cv.notify_all();
        watchdog.join();
        if (r.complete && r.move != Move::none()) {
            last = "exact: final lead " + std::to_string(r.value) + (chosen != r.move ? " (hardest of the equal moves)" : "");
            return chosen;
        }
    }
    if (options.goal != EndgameGoal::Points) {
        // No proof, a target goal: a move onto a target if there is one (First: it
        // wins at once); else the fallback, which plays for points.
        for (Move m : moves)
            if (m != Move::none() && (options.targets >> m.to_sq() & 1)) { last = "target taken (no proof)"; return m; }
    }
    if (fallback) {
        const Move f = fallback->play(yolah);
        for (Move m : moves)
            if (m == f) { last = "fallback"; return f; }
        // the fallback crossed a wall (it knows nothing of them): the legal move that
        // leaves us the most moves against the opponent's
        Move pick = moves[0];
        long best = std::numeric_limits<long>::min();
        for (Move m : moves) {
            Yolah c = yolah;
            c.play(m);
            Yolah::MoveList a, b;
            gen_moves(c, yolah.current_player(), a);
            gen_moves(c, Yolah::other_player(yolah.current_player()), b);
            const long k = long(a.size()) - long(b.size());
            if (k > best) best = k, pick = m;
        }
        last = "fallback replaced (a wall)";
        return pick;
    }
    last = "no proof, first move";
    return moves[0];
}
