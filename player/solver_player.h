#ifndef SOLVER_PLAYER_H
#define SOLVER_PLAYER_H
#include "player.h"
#include "endgame_solver.h"
#include <memory>

// The exact endgame solver as a player: in a position with at most "max free"
// free squares, it searches the game to its very end (EndgameSolver, exact
// final score) and plays a move that maximises its final lead. Maximising the
// final lead is the best defence against every goal of the form "win by at
// least N", whatever N: a puzzle's opponent that cannot be beaten by luck.
// Several moves often keep the best value (always, in a lost position: every move loses
// against perfect play). The solver then plays the hardest of them for the opponent: the
// one after which the fewest replies keep the opponent's best value, then a target taken,
// then the most mobility (SolverPlayer::hardest): it keeps fighting when it is lost.
// Goal "keys", lost: first the moves that put the loss off the longest (loss_delay).
// When the position has more free squares, or the proof does not finish within
// "microseconds", it plays the move of its "fallback" player (any player
// configuration, e.g. the dev minimax), or a legal move if it has none.
//
//   { "name": "SolverPlayer", "microseconds": 5000000, "max free": 36,
//     "tt bits": 22, "nb threads": 8, "fallback": { ...a player configuration... },
//     "goal": "points" | "collect" | "first" | "all" | "keys", "targets": "<64-bit mask>",
//     "only black": "<mask>", "only white": "<mask>", "order": [64 numbers] }
//
// "goal" and "targets" (the app's target puzzles, EndgameGoal): the solver then
// plays for the targets; without a proof it takes a target when it can (First:
// that wins), else the fallback plays (for points). "only black" / "only white" (the
// targets of one side) and "order" (by square, 0: none): the walls of game/target_rules.h;
// every move then follows them (a fallback move that crosses a wall is replaced).
// "keys" (game/key_rules.h): the key pieces and the limit come from the game (set_state);
// without a proof, the move whose worst reply leaves its key pieces the most room (keys_guess).
//
// The solver's "pass rule" (a player who must pass has lost) is off: it only
// holds for positions reached by normal play, and a puzzle's starting bonus
// can let a blocked player win. The transposition table is kept from move to
// move: its values depend on the board only, so the next solves reuse them.
class SolverPlayer : public Player {
    json cfg;
    uint64_t microseconds;
    int max_free;
    EndgameSolver::Options options;
    EndgameSolver solver;
    TargetRules rules;   // the walls (options.only, options.order); walled: some
    bool walled = false;
    void gen_moves(const Yolah& y, Yolah::MoveList& ml) const { walled ? rules.moves(y, ml) : y.moves(ml); }
    void gen_moves(const Yolah& y, int side, Yolah::MoveList& ml) const { walled ? rules.moves(y, side, ml) : y.moves(uint8_t(side), ml); }
    bool over(const Yolah& y) const { return walled ? rules.over(y) : y.game_over(); }
    std::unique_ptr<Player> fallback;
    std::atomic_bool stop_proof{false};   // the proof's stop: its watchdog or request_stop
    std::atomic_bool stop_asked{false};   // request_stop: no fallback after the proof
    std::string last;   // what the last move came from (info)
    // What the board does not tell (set by the game, set_state): "all", the sides that can
    // no longer take all their targets; "keys", the key pieces and the plies left.
    struct State {
        uint8_t dead = 0;
        KeyState keys;
    };
    State state;
    int move_value(const Yolah& y, const State& s, Move m, const std::atomic_bool* stop, bool& ok);
    State after(const Yolah& y, const State& s, Move m) const;
    // Whether m ends the game at once ("first": a target; "all": its last target; "keys": a
    // key piece blocked, or the limit), and its value for the side to move.
    bool ends(const Yolah& y, const State& s, Move m, int& value) const;
    Move keys_guess(const Yolah& y, const Yolah::MoveList& moves) const;
    int loss_delay(const Yolah& y, Move m, const std::atomic_bool* stop, bool& ok);
    Move hardest(const Yolah& y, const Yolah::MoveList& moves, int best, Move found, const std::atomic_bool* stop);
public:
    // Goal "all": who took the targets is not on the board; the game tells, before play():
    // bit `side` set when a target of nobody was taken by that side's opponent.
    // Goal "keys": where the key pieces stand, and the plies left before the limit.
    void set_state(uint8_t dead, const KeyState& keys) { state = {dead, keys}; }
    explicit SolverPlayer(const json& j);
    Move play(Yolah yolah) override;
    void request_stop() override { stop_asked = true; stop_proof = true; if (fallback) fallback->request_stop(); }
    std::string info() override { return last; }
    json config() override { return cfg; }
};

#endif
