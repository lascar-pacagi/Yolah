#include "baby_player.h"

BabyPlayer::BabyPlayer(const json& j)
    : cfg(j), strategy(j.at("weights").get<std::string>()), fallback(Player::create(j.at("fallback"))) {}

Move BabyPlayer::play(Yolah y) {
    // a player already blocked, a position with the scores apart: no longer "who is blocked first"
    if (const auto a = strategy.answer(y); a && a->promise >= 0) {
        last = a->exact ? "exact solver" : "table";
        return a->move;
    }
    last = "fallback";
    return fallback->play(y);
}

std::string BabyPlayer::info() {
    return "Baby Yolah solved, " + std::to_string(strategy.size()) + " positions" + (last.empty() ? "" : ", last move: " + last);
}
