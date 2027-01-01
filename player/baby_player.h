#ifndef BABY_PLAYER_H
#define BABY_PLAYER_H
#include "baby_strategy.h"
#include "player.h"
#include <memory>

// The perfect player: BabyStrategy, and its "fallback" (any player configuration) in the
// positions that the strategy never reaches: a game it did not play from the start, or a
// position already lost.
//   { "name": "BabyPlayer", "weights": "../models/baby_yolah.bin", "fallback": { ... } }
class BabyPlayer : public Player {
    json cfg;
    BabyStrategy strategy;
    std::unique_ptr<Player> fallback;
    std::string last;   // what the last move came from (info)
public:
    explicit BabyPlayer(const json& j);
    Move play(Yolah y) override;
    std::string info() override;
    void game_over(Yolah y) override { fallback->game_over(y); }
    void request_stop() override { fallback->request_stop(); }
    json config() override { return cfg; }
};

#endif
