#ifndef NORMAL_PLAY_SOLVER_H
#define NORMAL_PLAY_SOLVER_H
// normal_play_solver — Yolah's result (win / draw / loss) as a game of "who is
// blocked first", without any score (doc/solving.html, the weak-solving project).
//
// Before the first pass, the scores are equal at Black's turn and Black leads by
// one at White's turn; a blocked player stays blocked. So the result depends only
// on who is blocked first:
//   • Black to move and blocked: a draw if White is blocked too (the game is over,
//     the scores equal), else a White win (White plays on);
//   • White to move and blocked: a Black win (Black leads and White plays no more).
// The game is therefore a normal-play game (the player who cannot move loses),
// except the mutual block at Black's turn, a draw. Values: +1 / 0 / −1 for the side
// to move. The rule is not symmetric in the colours: only the 8 symmetries of the
// board keep values (no colour swap).
//
// Private regions (player/solo_region.h): a region of free squares only one side
// reaches is a reserve of tempos whose size the cluster solver knows. In this game
// only the DIFFERENCE of the reserves matters (an extra tempo on each side cancels:
// whenever one side spends it, the other answers with its own). A private region is
// therefore taken off the board (its squares become holes) and its size added to a
// signed credit (Black's tempos − White's); the side with a positive credit may
// "spend" one tempo as a move. Options (all exact): `credit` (the reduction),
// `canonical` (the table's key ignores dead pieces and squares nobody reaches, and
// takes the smallest of the 8 symmetric images).
//
// The validation: test/normal_play_check (the same results as EndgameSolver's win /
// draw / loss search with the pass rule on real game positions).
#include "game.h"
#include "solo_region.h"
#include <cstdint>
#include <memory>
#include <vector>

class NormalPlaySolver {
public:
    struct Options {
        int tt_bits = 22;
        bool credit = true;
        bool canonical = true;
        int region_min_free = 0;   // the reduction only with at least this many free squares (0: always)
    };
    explicit NormalPlaySolver(const Options& o);
    // +1 / 0 / −1 for the side to move of y (a real game position: no pass yet).
    int solve(const Yolah& y);
    // Does the side to move of y get at least t (−1, 0 or +1)? A null-window search that
    // reuses the table: right after solve(), the positions of its proof answer at once.
    bool at_least(const Yolah& y, int t);
    // The table's best move for y, mapped back from the table's canonical frame to y's;
    // Move::none() if the table has none (a hint only: check it with at_least).
    Move hint(const Yolah& y);
    uint64_t nodes = 0;

private:
    struct State { uint64_t b, w, h; int stm; int credit; };   // credit: Black's tempos − White's
    // work: the nodes its last search took (capped), for the replacement. The table goes by
    // buckets of two entries: the first keeps the costliest position, the second the latest.
    struct Entry { uint64_t key; int8_t lo, hi; uint8_t from, to; uint32_t work; };
    Options opt;
    std::vector<Entry> table;
    uint64_t mask;
    solo::Solver solo;
    int search(State s, int alpha, int beta);
    Entry* probe(uint64_t k);
    void store(uint64_t k, int lo, int hi, Move m, uint64_t work);
    void reduce(State& s);
    uint64_t key(const State& s, int* sym_used = nullptr) const;
};

#endif
