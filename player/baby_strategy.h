#ifndef BABY_STRATEGY_H
#define BABY_STRATEGY_H
#include "baby_table.h"
#include "normal_play_solver.h"
#include <optional>
#include <string>

// The solved strategy of Baby Yolah, complete: its table down to `cut` free squares, then the
// exact solver, which finds the best result at once (a win too, if the opponent's mistakes
// left one).
class BabyStrategy {
    baby::Table table;
    NormalPlaySolver solver;
public:
    struct Answer {
        Move move;
        int promise;       // what the side to move gets at least: +1, 0, −1
        bool exact;        // from the solver: exactly that
    };
    explicit BabyStrategy(const std::string& file);
    const Yolah& start() const { return table.start; }
    int cut() const { return table.cut; }
    size_t size() const { return table.records.size(); }
    std::optional<Answer> answer(const Yolah& y);          // nullopt: a position the strategy never reaches
    // The result after each legal move, for the side that plays it: known with at most `cut` + 1 free squares,
    // and for the first two plies as far as the values go.
    std::optional<int> after(const Yolah& y, Move m);
};

#endif
