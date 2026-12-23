#ifndef POLICY_PLAYER_H
#define POLICY_PLAYER_H
// policy_player.h — the "intuitive" player: no search at all. One call of the
// value/policy network per move (the same networks and backends as the
// AlphaZero MCTS player: nn::make_evaluator, .bin for the CPU backend, .ts for
// libtorch), then the move the policy head prefers.
//
// Configuration (json):
//   "name": "PolicyPlayer"
//   "weights", "backend", "device", "fp16"   as for AlphaZeroMCTSPlayer
//   "temperature"          0 (default) = the most probable move; T > 0 = a move
//                          drawn with probability ∝ softmax(logits / T)
//   "temperature cutoff"   the temperature applies to the first N plies of the
//                          game only (0 = the whole game); after it, the best move
//   "depth"                1 (default): the policy alone. 2: a plain minimax of 2 plies,
//                          no heuristic, no table: each of its moves, then each reply,
//                          and the network's VALUE of every position reached (in batches
//                          of "eval batch", 256); a finished game counts as its result
//                          (+1 / 0 / −1). The move whose worst reply leaves the best value;
//                          ties (within 0.01) go to the policy's preferred move. With a
//                          temperature: a draw by the policy among the moves within
//                          0.1 · T of the best value.
//   "seed"                 of the draw (0 = from the clock)
//   "verbose"              prints the value and the top moves
#include "player.h"
#include "nn_evaluator.h"
#include <array>
#include <atomic>
#include <memory>
#include <vector>
#include <random>
#include <string>

class PolicyPlayer : public Player {
public:
    explicit PolicyPlayer(const json& config);
    Move play(Yolah) override;
    void request_stop() override { stop = true; }   // two plies: between two batches
    std::string info() override;
    json config() override;

    // The network's last outputs: the value for the side to move, the move probabilities.
    float last_value() const { return value; }

    // What the network sees in a position (the application's "intentions" and "cases qui
    // comptent", whoever is to move): every legal move with its probability (the softmax of
    // the policy's logits), the value for the side to move, and with `map` the weight of
    // each free square: the value lost by the side to move when that square alone becomes a
    // hole (all of them evaluated in one batch). delta > 0: the square helps the side to
    // move; < 0: it helps the opponent. Not thread-safe with play() (one caller at a time).
    struct Insight {
        std::vector<Move> moves;
        std::vector<float> prob;
        float value = 0;
        bool has_map = false;
        uint64_t map_squares = 0;            // the squares weighed (the free squares)
        std::array<float, 64> delta{};
    };
    Insight insight(const Yolah& y, bool map);

private:
    json cfg;
    std::atomic_bool stop{false};
    std::unique_ptr<nn::Evaluator> net;
    double temperature;
    int temperature_cutoff;
    int depth;
    size_t eval_batch;
    Move play_two_plies(const Yolah& y, const Yolah::MoveList& moves, const float* logits, bool draw);
    bool verbose;
    std::mt19937_64 prng;
    float value = 0;
};

#endif
