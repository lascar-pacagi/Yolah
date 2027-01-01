#include "baby_strategy.h"
#include <algorithm>
#include <bit>

namespace {
std::vector<Move> legal(const Yolah& y) {
    Yolah::MoveList l;
    y.moves(l);
    return {l.begin(), l.end()};
}
Yolah played(Yolah y, Move m) { y.play(m); return y; }
int nb_free(const Yolah& y) { return std::popcount(y.free_squares()); }
NormalPlaySolver::Options options() {
    NormalPlaySolver::Options o;
    o.tt_bits = 20;        // 2^20 entries of 16 bytes: 16 MB
    return o;
}
}   // namespace

BabyStrategy::BabyStrategy(const std::string& file) : solver(options()) { table.load(file); }

std::optional<BabyStrategy::Answer> BabyStrategy::answer(const Yolah& y) {
    std::vector<Move> moves = legal(y);
    if (moves[0] == Move::none()) return Answer{moves[0], -1, false};   // blocked: nothing to choose
    if (nb_free(y) > table.cut) {
        const auto a = table.answer(y);
        if (!a) return std::nullopt;
        return Answer{a->move, a->promise, false};
    }
    // The moves that leave the opponent the fewest replies first; the first that keeps the result.
    std::vector<std::pair<size_t, Move>> order;
    for (Move m : moves) order.push_back({legal(played(y, m)).size(), m});
    std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.first < b.first; });
    const int v = solver.solve(y);
    for (auto& [replies, m] : order)
        if (!solver.at_least(played(y, m), 1 - v)) return Answer{m, v, true};
    return Answer{order[0].second, v, true};
}

std::optional<int> BabyStrategy::after(const Yolah& y, Move m) {
    const Yolah c = played(y, m);
    if (nb_free(c) <= table.cut) return -solver.solve(c);
    const int me = y.current_player() == Yolah::BLACK ? 1 : -1;
    if (const auto v = table.value(c)) return me * *v;
    if (me == -1 || nb_free(y) != nb_free(table.start)) return std::nullopt;
    int worst = 1;         // Black's first move: White takes the best of its replies, all known
    for (Move r : legal(c)) {
        const auto v = table.value(played(c, r));
        if (!v) return std::nullopt;
        worst = std::min(worst, *v);
    }
    return worst;
}
