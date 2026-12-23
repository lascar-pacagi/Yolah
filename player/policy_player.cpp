#include "policy_player.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

PolicyPlayer::PolicyPlayer(const json& j) : cfg(j) {
    if (!j.contains("weights")) throw std::invalid_argument("weights key expected");
    net = nn::make_evaluator(j);
    temperature = j.value("temperature", 0.0);
    temperature_cutoff = j.value("temperature cutoff", 0);
    verbose = j.value("verbose", false);
    depth = j.value("depth", 1);
    if (depth != 1 && depth != 2) throw std::invalid_argument("depth 1 or 2 expected");
    eval_batch = j.value("eval batch", size_t(256));
    const uint64_t seed = j.value("seed", uint64_t(0));
    prng.seed(seed ? seed : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
}

Move PolicyPlayer::play(Yolah yolah) {
    stop = false;
    if (yolah.game_over()) return Move::none();
    Yolah::MoveList moves;
    yolah.moves(moves);   // a blocked side gets the single move Move::none() (the pass)
    const size_t n = moves.size();
    if (n == 1) return moves[0];
    nn::Request req{&yolah, moves.data(), uint16_t(n)};
    nn::Result res;
    net->evaluate({&req, 1}, {&res, 1});
    value = res.value;

    const bool draw = temperature > 0 && (temperature_cutoff == 0 || yolah.nb_plies() < temperature_cutoff);
    if (depth == 2) return play_two_plies(yolah, moves, res.logits, draw);
    size_t best = std::max_element(res.logits, res.logits + n) - res.logits;
    if (draw) {
        std::vector<double> p(n);
        for (size_t i = 0; i < n; i++) p[i] = std::exp((res.logits[i] - res.logits[best]) / temperature);
        best = std::discrete_distribution<size_t>(p.begin(), p.end())(prng);
    }
    if (verbose) {
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return res.logits[a] > res.logits[b]; });
        double z = 0;
        for (size_t i = 0; i < n; i++) z += std::exp(res.logits[i] - res.logits[order[0]]);
        std::cout << "policy player: value " << value << ", top moves";
        for (size_t k = 0; k < std::min<size_t>(5, n); k++)
            std::cout << ' ' << moves[order[k]] << ' ' << std::exp(res.logits[order[k]] - res.logits[order[0]]) / z;
        std::cout << ", played " << moves[best] << '\n';
    }
    return moves[best];
}

namespace {
// The result of a finished game for `me`: +1, 0, −1.
float result(const Yolah& y, uint8_t me) {
    const int d = y.score(me) - y.score(1 - me);
    return d > 0 ? 1.0f : d < 0 ? -1.0f : 0.0f;
}
}

Move PolicyPlayer::play_two_plies(const Yolah& y, const Yolah::MoveList& moves, const float* logits, bool draw) {
    const uint8_t me = y.current_player();
    const size_t n = moves.size();
    // the leaves: after each of my moves, each reply; a finished game is valued at once
    std::vector<Yolah> leaves;
    std::vector<std::vector<int>> leaf_of(n);   // a leaf's index, or −2 − r for a finished game of result r (−1, 0, +1)
    for (size_t i = 0; i < n; i++) {
        Yolah c = y;
        c.play(moves[i]);
        if (c.game_over()) { leaf_of[i].push_back(-2 - int(result(c, me))); continue; }
        Yolah::MoveList replies;
        c.moves(replies);
        for (Move r : replies) {
            Yolah g = c;
            g.play(r);
            if (g.game_over()) leaf_of[i].push_back(-2 - int(result(g, me)));
            else {
                leaf_of[i].push_back(int(leaves.size()));
                leaves.push_back(g);
            }
        }
    }
    // their values, for me, in batches (only the value head is read: one dummy move each)
    static const Move none = Move::none();
    std::vector<float> value_for_me(leaves.size());
    std::vector<nn::Request> req;
    std::vector<nn::Result> res;
    for (size_t a = 0; a < leaves.size(); a += eval_batch) {
        if (stop) return moves[std::max_element(logits, logits + n) - logits];   // the policy's move
        const size_t b = std::min(leaves.size(), a + eval_batch);
        req.clear();
        for (size_t k = a; k < b; k++) req.push_back({&leaves[k], &none, 1});
        res.resize(req.size());
        net->evaluate(req, res);
        for (size_t k = a; k < b; k++)
            value_for_me[k] = leaves[k].current_player() == me ? res[k - a].value : -res[k - a].value;
    }
    // minimax: my move's value is its worst reply's
    std::vector<float> v(n, 2.0f);
    for (size_t i = 0; i < n; i++)
        for (int l : leaf_of[i]) v[i] = std::min(v[i], l >= 0 ? value_for_me[l] : float(-2 - l));
    const float top = *std::max_element(v.begin(), v.end());
    const float margin = draw ? 0.1f * float(temperature) : 0.01f;
    size_t best = n;
    std::vector<double> p(n, 0.0);
    for (size_t i = 0; i < n; i++) {
        if (v[i] < top - margin) continue;
        if (best == n || logits[i] > logits[best]) best = i;
    }
    if (draw) {
        for (size_t i = 0; i < n; i++)
            if (v[i] >= top - margin) p[i] = std::exp((logits[i] - logits[best]) / temperature);
        best = std::discrete_distribution<size_t>(p.begin(), p.end())(prng);
    }
    if (verbose)
        std::cout << "policy player (2 plies): " << leaves.size() << " positions evaluated, best value " << top
                  << ", played " << moves[best] << " (value " << v[best] << ")\n";
    value = v[best];
    return moves[best];
}

PolicyPlayer::Insight PolicyPlayer::insight(const Yolah& y, bool map) {
    Insight in;
    if (y.game_over()) return in;
    Yolah::MoveList moves;
    y.moves(moves);
    const size_t n = moves.size();
    nn::Request req{&y, moves.data(), uint16_t(n)};
    nn::Result res;
    net->evaluate({&req, 1}, {&res, 1});
    in.value = res.value;
    const float top = *std::max_element(res.logits, res.logits + n);
    double z = 0;
    for (size_t i = 0; i < n; i++) z += std::exp(double(res.logits[i] - top));
    for (size_t i = 0; i < n; i++) {
        in.moves.push_back(moves[i]);
        in.prob.push_back(float(std::exp(double(res.logits[i] - top)) / z));
    }
    if (!map) return in;
    // each free square in turn made a hole, the same side to move (only the value is read)
    static const Move none = Move::none();
    std::vector<Yolah> occ;
    std::vector<int> sq;
    for (uint64_t b = y.free_squares(); b; b &= b - 1) {
        const int s = std::countr_zero(b);
        Yolah c = y;
        c.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard() | (uint64_t(1) << s),
                    y.score().first, y.score().second, y.nb_plies());
        occ.push_back(c);
        sq.push_back(s);
    }
    std::vector<nn::Request> reqs;
    std::vector<nn::Result> outs;
    for (size_t a = 0; a < occ.size(); a += eval_batch) {
        const size_t b = std::min(occ.size(), a + eval_batch);
        reqs.clear();
        for (size_t k = a; k < b; k++) reqs.push_back({&occ[k], &none, 1});
        outs.resize(reqs.size());
        net->evaluate(reqs, outs);
        for (size_t k = a; k < b; k++) {
            in.delta[sq[k]] = in.value - outs[k - a].value;
            in.map_squares |= uint64_t(1) << sq[k];
        }
    }
    in.has_map = true;
    return in;
}

std::string PolicyPlayer::info() {
    return "policy player (no search, " + net->info() + ")";
}

json PolicyPlayer::config() {
    json j = cfg;
    j["name"] = "PolicyPlayer";
    j["temperature"] = temperature;
    j["temperature cutoff"] = temperature_cutoff;
    j["depth"] = depth;
    return j;
}
