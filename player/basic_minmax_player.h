#ifndef BASIC_MINMAX_PLAYER_H
#define BASIC_MINMAX_PLAYER_H
#include "player.h"
#include "heuristic.h"
#include <atomic>
#include <functional>

class BasicMinMaxPlayer : public Player {
    using heuristic_eval = std::function<int32_t(uint8_t, const Yolah&)>;
    uint8_t depth;
    heuristic_eval heuristic;
    size_t nb_nodes = 0;
    std::atomic_bool stop{false};   // request_stop
    int32_t negamax(Yolah& yolah, int32_t alpha, int32_t beta, uint8_t depth);
    int32_t search(Yolah&, Move&);
    void sort_moves(Yolah&, Yolah::MoveList&);
public:
    BasicMinMaxPlayer(uint8_t depth, heuristic_eval = heuristic::evaluation);
    Move play(Yolah) override;
    void request_stop() override { stop = true; }
    std::string info() override;
    json config() override;
};

#endif
