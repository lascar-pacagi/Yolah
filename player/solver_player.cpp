#include "solver_player.h"
#include <algorithm>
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
    o.threads = j.value("nb threads", 1);   // shared work (split); the app caps it to its cores
    o.regions = j.value("regions", true);   // private regions as exact reserves (Points goal only: PointsSolver)
    // The app's puzzles: "goal" points / collect / first / all / keys, "targets" a 64-bit mask (a decimal string).
    const std::string goal = j.value("goal", std::string("points"));
    o.goal = goal == "collect" ? EndgameGoal::Collect : goal == "first" ? EndgameGoal::First : goal == "all" ? EndgameGoal::All
           : goal == "keys" ? EndgameGoal::Keys : EndgameGoal::Points;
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
    if (options.goal != EndgameGoal::Points && options.goal != EndgameGoal::Keys) {
        rules.targets = options.targets;
        rules.only[0] = options.only[0] & options.targets;
        rules.only[1] = options.only[1] & options.targets;
        for (int s = 0; s < 64; s++) rules.order[s] = options.order[size_t(s)];
        walled = rules.active();
    }
}

bool SolverPlayer::ends(const Yolah& y, const State& s, Move m, int& value) const {
    const int us = y.current_player();
    const bool hit = m != Move::none() && (options.targets >> m.to_sq() & 1);
    value = 1;
    if (options.goal == EndgameGoal::First) return hit;
    // "all": its last target, taken by itself all along (it can still finish)
    if (options.goal == EndgameGoal::All)
        return hit && !(s.dead >> us & 1) && (rules.eligible(us) & y.free_squares() & ~(uint64_t(1) << m.to_sq())) == 0;
    if (options.goal == EndgameGoal::Keys) {
        Yolah c = y;
        c.play(m);
        return s.keys.after(us, m).ends(c, us, value);
    }
    return false;
}
// The state after m: "all", a target of nobody taken (the opponent can no longer finish);
// "keys", the key piece that moved.
SolverPlayer::State SolverPlayer::after(const Yolah& y, const State& s, Move m) const {
    const int us = y.current_player();
    State a = s;
    if (options.goal == EndgameGoal::Keys) a.keys = s.keys.after(us, m);
    if (options.goal == EndgameGoal::All && m != Move::none() && (options.targets >> m.to_sq() & 1) && !(rules.only[us] >> m.to_sq() & 1))
        a.dead |= uint8_t(1 << (1 - us));
    return a;
}

// The value of move m for the side to move in y (the goal's: points, targets taken
// from now on, first landing, or all its targets first), by the solver; ok = false when
// it was stopped. s: what the board does not tell, in y.
int SolverPlayer::move_value(const Yolah& y, const State& s, Move m, const std::atomic_bool* stop, bool& ok) {
    const bool hit = m != Move::none() && (options.targets >> m.to_sq() & 1);
    if (int v; ends(y, s, m, v)) return v;
    Yolah c = y;
    c.play(m);
    const int gain = options.goal == EndgameGoal::Collect && hit ? 1 : 0;
    if (over(c)) {
        if (options.goal != EndgameGoal::Points) return gain;
        const auto [b, w] = c.score();
        return y.current_player() == Yolah::BLACK ? int(b) - int(w) : int(w) - int(b);
    }
    const State a = after(y, s, m);
    const EndgameSolver::Result r = solver.solve(c, false, stop, nullptr, a.dead, &a.keys);
    ok = ok && r.complete;
    return gain - r.value;
}

// Goal "keys", a losing move m: the plies after it before the opponent shuts in one of our key
// pieces against our best defence (0: m ends the game). The smallest limit L at which the
// opponent still wins (with a limit, our key pieces hold at its end: no win for it), by
// bisection; ok = false when stopped.
int SolverPlayer::loss_delay(const Yolah& y, Move m, const std::atomic_bool* stop, bool& ok) {
    if (int v; ends(y, state, m, v)) return 0;
    Yolah c = y;
    c.play(m);
    const State a = after(y, state, m);
    int lo = 1, hi = a.keys.left >= 0 ? a.keys.left : 2 * std::popcount(c.free_squares()) + 2;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        KeyState k = a.keys;
        k.left = mid;
        const EndgameSolver::Result r = solver.solve(c, false, stop, nullptr, a.dead, &k);
        if (!r.complete) { ok = false; return 0; }
        if (r.value > 0) hi = mid; else lo = mid + 1;
    }
    return lo;
}

// Among the moves that keep the best value (when several do, typically all of them in a
// lost position), the one that is hardest for the opponent: after it, the largest share of its
// replies are mistakes (they lose some of its best value); then a target taken now, then the
// most mobility against the opponent's. A share, not the number of good replies: a forced
// reply is the only good one, and no trap. The value played stays the exact best one.
Move SolverPlayer::hardest(const Yolah& y, const Yolah::MoveList& moves, int best, Move found, const std::atomic_bool* stop) {
    const uint8_t me = y.current_player(), opp = Yolah::other_player(me);
    std::vector<Move> equal;
    bool ok = true;
    // Goal "keys", lost, with key pieces of its own: every move is worth the loss (−1); first
    // the moves that put it off the longest (when no move leaves room for a mistake, a move that
    // shuts its own key piece in could otherwise be chosen). Out of time: a move that does not end the game.
    if (options.goal == EndgameGoal::Keys && best < 0 && state.keys.pieces[me]) {
        Move alive = found;
        for (Move m : moves)
            if (int v; !ends(y, state, m, v)) { alive = m; break; }
        std::vector<int> delay;
        for (Move m : moves) {
            delay.push_back(loss_delay(y, m, stop, ok));
            if (!ok) return alive;
        }
        const int longest = *std::max_element(delay.begin(), delay.end());
        for (size_t i = 0; i < moves.size(); i++)
            if (delay[i] == longest) equal.push_back(moves[i]);
        if (equal.size() < 2) return equal[0];
    }
    else {
        for (Move m : moves) {
            if (move_value(y, state, m, stop, ok) == best) equal.push_back(m);
            if (!ok) return found;   // out of time: the solver's own move
        }
        if (equal.size() < 2) return found;
    }
    Move pick = equal[0];
    long best_key = std::numeric_limits<long>::min();
    for (Move m : equal) {
        int end_value = 0;
        const bool ended = ends(y, state, m, end_value);
        if (ended && end_value > 0) return m;   // it wins at once
        Yolah c = y;
        c.play(m);
        long share = 0;   // of mistakes among the replies, in ten-millionths (two different shares: 1800 apart at least)
        if (!ended && !over(c)) {
            Yolah::MoveList replies;
            gen_moves(c, replies);
            int opp_best = std::numeric_limits<int>::min();
            std::vector<int> vals;
            for (Move h : replies) {
                vals.push_back(move_value(c, after(y, state, m), h, stop, ok));
                if (!ok) return found;
                opp_best = std::max(opp_best, vals.back());
            }
            const auto mistakes = std::count_if(vals.begin(), vals.end(), [&](int v) { return v < opp_best; });
            share = 10000000L * long(mistakes) / long(vals.size());
        }
        Yolah::MoveList a, b;
        gen_moves(c, me, a);
        gen_moves(c, opp, b);
        const bool hit = m != Move::none() && (options.targets >> m.to_sq() & 1);
        const long key = share + 1000L * (options.goal != EndgameGoal::Points && hit) + (long(a.size()) - long(b.size()));
        if (key > best_key) best_key = key, pick = m;
    }
    return pick;
}

// Goal "keys" without a proof (the fallback plays for points, which means nothing here): the
// move whose worst reply leaves the best room, two plies deep. The room of a side: its key
// piece with the fewest free squares around it (the next to be shut in), from 0 to 8; a side
// without key pieces counts 8. The value: our room − the opponent's; a move that ends the game
// counts its result first (a win, a draw, a loss).
Move SolverPlayer::keys_guess(const Yolah& y, const Yolah::MoveList& moves) const {
    auto room = [](const KeyState& k, const Yolah& p, int side) {
        int r = 8;
        const uint64_t free = p.free_squares();
        for (uint64_t b = k.pieces[side]; b; b &= b - 1) r = std::min(r, std::popcount(shift_all_directions(b & -b) & free));
        return r;
    };
    const int us = y.current_player(), them = 1 - us;
    Move pick = moves[0];
    int best = std::numeric_limits<int>::min();
    for (Move m : moves) {
        int v;
        int score;
        if (ends(y, state, m, v)) score = 1000 * v;
        else {
            Yolah c = y;
            c.play(m);
            const State a = after(y, state, m);
            Yolah::MoveList replies;
            gen_moves(c, replies);
            score = std::numeric_limits<int>::max();
            for (Move h : replies) {
                int w;
                int sc;
                if (ends(c, a, h, w)) sc = -1000 * w;
                else {
                    Yolah d = c;
                    d.play(h);
                    const KeyState k = after(c, a, h).keys;
                    sc = room(k, d, us) - room(k, d, them);
                }
                score = std::min(score, sc);
            }
        }
        if (score > best) best = score, pick = m;
    }
    return pick;
}

Move SolverPlayer::play(Yolah yolah) {
    stop_asked = false;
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
        const EndgameSolver::Result r = solver.solve(yolah, false, &stop, nullptr, state.dead, &state.keys);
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
    if (stop_asked) { last = "stopped"; return moves[0]; }
    if (options.goal == EndgameGoal::Keys) {   // no proof: two plies on the key pieces' room (keys_guess)
        last = "no proof (key pieces' room)";
        return keys_guess(yolah, moves);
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
