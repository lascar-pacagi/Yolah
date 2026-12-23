// robustness_check — the engines at their limits: the most moves a position can have, the
// longest line, too little time, a stop in the middle of a search, a missing or broken network
// file, a backend that fails. Prints one line per check; the exit code is the number of failures.
//
//   robustness_check        (from book/, app/ or any folder next to config/)
//
// Built against the app's engine library, like keys_check; it says the most when the library is
// built with -fsanitize=address,undefined.
#include "alphazero_mcts.h"
#include "basic_minmax_player.h"
#include "batched_evaluator.h"
#include "endgame_solver.h"
#include "features_net_player.h"
#include "heuristic.h"
#include "magic.h"
#include "MCTS_mem_player.h"
#include "minmax_nnue_dev_player.h"
#include "minmax_nnue_quantized_player.h"
#include "minmax_player.h"
#include "nnue_quantized.h"
#include "player.h"
#include "solo_region.h"
#include "solver_player.h"
#include "zobrist.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory_resource>
#include <random>
#include <thread>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::fprintf(stderr, "%s %s\n", ok ? "ok    " : "FAILED", what.c_str());
    failures += !ok;
}
static Square sq(const char* s) { return Square((s[1] - '1') * 8 + s[0] - 'a'); }
static uint64_t bits(std::initializer_list<const char*> l) {
    uint64_t b = 0;
    for (const char* s : l) b |= square_bb(sq(s));
    return b;
}
static bool legal(const Yolah& y, Move m) {
    Yolah::MoveList l;
    y.moves(l);
    return std::find(l.begin(), l.end(), m) != l.end();
}
static double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
static json config(const char* file, const json& over = {}) {
    std::ifstream f(std::string("../config/") + file);
    json j = json::parse(f, nullptr, true, true);
    j.update(over);
    return j;
}
static json dev(const json& over = {}) {
    json j = config("search_study/dev_u29.cfg", {{"tt size", 16}, {"nb threads", 2}, {"verbose", false}});
    j.update(over);
    return j;
}

// A network that answers anything, and fails at its nth call.
struct FailingEvaluator : nn::Evaluator {
    std::atomic<int> calls{0};
    int fail_at;
    explicit FailingEvaluator(int n) : fail_at(n) {}
    void evaluate(std::span<const nn::Request> in, std::span<nn::Result> out) override {
        if (++calls >= fail_at && fail_at > 0) throw std::runtime_error("backend lost");
        for (size_t i = 0; i < in.size(); i++) {
            out[i].value = 0;
            for (int m = 0; m < in[i].nb_moves; m++) out[i].logits[m] = float(m % 7) * 0.1f;
        }
    }
    size_t preferred_batch_size() const override { return 8; }
    std::string info() const override { return "failing"; }
    void reload(const std::string&) override {}
};

int main() {
    magic::init();
    zobrist::init();
    std::cout.setstate(std::ios::failbit);   // the players' own messages

    // ── the most moves ──
    Yolah y76;
    for (auto [a, b] : {std::pair{"a1", "c1"}, {"d4", "a7"}, {"d5", "b3"}, {"a7", "a5"}, {"h8", "f8"}, {"h1", "h2"}, {"e4", "g6"}, {"h2", "e2"}}) {
        const Move m(sq(a), sq(b));
        check(legal(y76, m), std::string("8 plies to 76 moves: ") + a + b);
        y76.play(m);
    }
    Yolah y100, y92;
    y100.set_state(bits({"c2", "e3", "d5", "f6"}), 0, 0, 0, 0, 0);
    y92.set_state(bits({"c2", "e3", "d5", "f6"}), bits({"a1", "a8", "h1", "h8"}), 0, 0, 0, 0);
    Yolah::MoveList l;
    y76.moves(l);
    check(l.size() == 76, "76 moves after 8 plies");
    y100.moves(l);
    check(l.size() == Yolah::MAX_NB_MOVES, "MAX_NB_MOVES moves on the open board");
    const std::vector<std::pair<const char*, json>> players = {
        {"basic_minmax", config("basic_mm_player.cfg", {{"depth", 2}})},
        {"minmax", config("mm_player.cfg", {{"microseconds", 50000}, {"tt size", 16}, {"nb threads", 2}})},
        {"nnue193", config("mm_nnue_quantized_models_player.cfg", {{"microseconds", 50000}, {"tt size", 16}, {"nb threads", 2}})},
        {"features", config("mm_features119_quantized_player.cfg", {{"microseconds", 50000}, {"tt size", 16}, {"nb threads", 2}})},
        {"mcts", config("mcts_player.cfg", {{"microseconds", 50000}, {"nb threads", 3}})},
        {"dev", dev({{"microseconds", 100000}})},
    };
    for (auto& [name, cfg] : players) {
        auto p = Player::create(cfg);
        for (const Yolah& y : {y76, y92}) check(legal(y, p->play(y)), std::string(name) + ": plays with " + (&y == &y92 ? "more than 90" : "many") + " moves");
        // ── too little time, a stop ──
        if (!cfg.contains("microseconds")) continue;
        json fast = cfg, slow = cfg;
        fast["microseconds"] = 1;
        slow["microseconds"] = 20000000;
        auto f = Player::create(fast);
        check(legal(Yolah(), f->play(Yolah())), std::string(name) + ": a legal move in 1 microsecond");
        auto s = Player::create(slow);
        std::jthread stopper([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); s->request_stop(); });
        const auto t0 = std::chrono::steady_clock::now();
        const Move m = s->play(Yolah());
        check(legal(Yolah(), m) && since(t0) < 5, std::string(name) + ": stopped in " + std::to_string(since(t0)) + " s");
    }
    {
        auto s = Player::create(config("basic_mm_player.cfg", {{"depth", 9}}));
        std::jthread stopper([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); s->request_stop(); });
        const auto t0 = std::chrono::steady_clock::now();
        const Move m = s->play(Yolah());
        check(legal(Yolah(), m) && since(t0) < 2, "basic_minmax: stopped in " + std::to_string(since(t0)) + " s");
    }
    {   // the exact solver: a proof out of reach, then no fallback once stopped
        json f = dev({{"microseconds", 5000000}});
        auto s = Player::create({{"name", "SolverPlayer"}, {"microseconds", 20000000}, {"max free", 60}, {"tt bits", 18}, {"fallback", f}});
        std::jthread stopper([&] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); s->request_stop(); });
        const auto t0 = std::chrono::steady_clock::now();
        const Move m = s->play(Yolah());
        check(legal(Yolah(), m) && since(t0) < 2, "solver: stopped in " + std::to_string(since(t0)) + " s");
    }

    // ── the longest line: one piece against none, a pass after each move ──
    {
        Yolah y;
        y.set_state(bits({"a1"}), 0, 0, 0, 0, 1);   // White (no piece) passes first
        auto p = Player::create(dev({{"microseconds", 30000}}));
        Yolah best = y;
        // a tour of the board, rank after rank
        for (int r = 0, f = 0; !y.game_over();) {
            Move m = Move::none();
            if (y.current_player() == Yolah::BLACK) {
                const int from = r * 8 + f;
                if (r % 2 == 0 ? f < 7 : f > 0) f += r % 2 == 0 ? 1 : -1;
                else r++;
                m = Move(Square(from), Square(r * 8 + f));
            }
            if (!legal(y, m)) { check(false, "the tour of the board is legal"); break; }
            y.play(m);
            if (y.nb_plies() >= 112 && !y.game_over()) check(legal(y, p->play(y)), "dev: plays at ply " + std::to_string(y.nb_plies()));
        }
        check(y.nb_plies() == 127 && y.nb_plies() < Yolah::MAX_NB_PLIES, "the longest game: " + std::to_string(y.nb_plies()) + " plies");
    }

    // ── the heuristic: opposite for the two sides, in its bounds ──
    {
        std::mt19937_64 rng(1);
        long wrong = 0, big = 0;
        for (int g = 0; g < 3000; g++) {
            Yolah y;
            while (!y.game_over()) {
                const int b = heuristic::evaluation(Yolah::BLACK, y), w = heuristic::evaluation(Yolah::WHITE, y);
                wrong += b != -w || std::abs(b) > heuristic::MAX_VALUE;
                big += std::abs(b) == heuristic::MAX_VALUE;
                y.moves(l);
                y.play(l[rng() % l.size()]);
            }
        }
        check(wrong == 0 && big > 0, "heuristic: opposite values, " + std::to_string(big) + " at the bound");
    }

    // ── network files ──
    for (const char* file : {"/nonexistent.txt", "../config/mm_player.cfg"}) {
        bool caught = false;
        try {
            auto net = std::make_unique<NNUE_Quantized>();
            net->load(file);
        } catch (const std::exception&) { caught = true; }
        check(caught, std::string("NNUE_Quantized: std::exception for ") + file);
    }

    // ── a backend that fails ──
    for (int threads : {1, 4})
        for (int at : {1, 2, 9}) {
            nn::BatchingEvaluator net(std::make_unique<FailingEvaluator>(at), size_t(threads), 32);
            std::pmr::synchronized_pool_resource memory;
            az::SearchParams prm;
            prm.nb_threads = size_t(threads);
            prm.microseconds = 300000;
            prm.batch_size = 8;
            az::Search search(net, prm, &memory);
            int caught = 0;
            for (int k = 0; k < 2; k++)
                try { search.search(Yolah()); } catch (const std::exception&) { caught++; }
            check(caught == 2, "MCTS ResNet, " + std::to_string(threads) + " threads: the failure at call " + std::to_string(at) + " reaches the caller, twice");
        }

    // ── the clusters' table ──
    {
        solo::Solver a, b;
        b.memo_limit = 200;
        std::mt19937_64 rng(2);
        bool same = true, bounded = true;
        for (int k = 0; k < 300; k++) {
            uint64_t free = 0;
            for (int i = 0; i < 12; i++) free |= uint64_t(1) << (rng() % 24);
            const uint64_t piece = uint64_t(1) << (rng() % 24);
            free &= ~piece;
            same &= a.value(free, piece) == b.value(free, piece);
            bounded &= b.memo.size() <= 200;
        }
        check(same && bounded && a.memo.size() > 200, "solo::Solver: same values with a bounded table");
    }
    std::fprintf(stderr, "%d failure%s\n", failures, failures == 1 ? "" : "s");
    return failures;
}
