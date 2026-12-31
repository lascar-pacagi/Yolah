#ifndef MICRO_PLAYER_H
#define MICRO_PLAYER_H

#include "player.h"
#include <atomic>
#include <cstdint>

class MicroPlayer : public Player {
    const uint64_t thinking_time;
    std::atomic_bool stop{false};

public:
    explicit MicroPlayer(uint64_t microseconds);
    Move play(Yolah yolah) override;
    void request_stop() override { stop = true; }
    std::string info() override;
    json config() override;
};

#endif
