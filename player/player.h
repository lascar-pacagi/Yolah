#ifndef PLAYER_H 
#define PLAYER_H
#include "game.h"
#include <string>

struct Player {
    virtual ~Player() = default;
    virtual Move play(Yolah) = 0;
    virtual std::string info() {
        return "";
    }
    virtual void game_over(Yolah) {
    }
    // Asks the search under way (from another thread) to end as soon as it can and return
    // a legal move (the best found so far). A player whose search is instant ignores it.
    virtual void request_stop() {
    }
    virtual json config() = 0;
    static std::unique_ptr<Player> create(const json&);
};

#endif
