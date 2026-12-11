#ifndef TARGET_RULES_H
#define TARGET_RULES_H
// target_rules.h — the walls of the app's target puzzles.
//
// A target may belong to one side (`only[side]`): it counts for that side alone and is a
// WALL for the other, which can neither land on it nor slide through it. A target that
// belongs to nobody counts for whoever lands on it first (it is then taken: occupied, then
// a hole).
//
// A target may have an order k ≥ 1 (0: none). Each side follows its own sequence: the
// targets it may take (its own and those of nobody) that have an order. Its NEXT number is
// the smallest order among those still free; its targets of a larger order are walls for it
// until then. Several targets may share a number (any of them, in any order). A target of
// nobody taken by the opponent leaves the sequence (its square is no longer free): the
// next number follows. Targets with no order are never walls by order.
//
// Everything follows from the board: a target is taken when its square is no longer free
// (it starts free). So the walls, the moves and the end of the game depend on the position
// alone, and an exact solver's table works as is. But a side blocked now is no longer
// blocked for good: a wall may open when the opponent takes a target of nobody.
// The game ends when both sides are blocked (walls included).
#include "game.h"
#include <cstdint>

struct TargetRules {
    uint64_t targets = 0;         // every target square (a1 = bit 0)
    uint64_t only[2] = {0, 0};    // the targets of BLACK, of WHITE (the others: of nobody)
    uint8_t order[64] = {};       // by square: 0 no order, k ≥ 1 its number

    // Any wall at all: without, the rules are those of the game (and the code paths too).
    bool active() const {
        if (only[0] | only[1]) return true;
        for (uint64_t b = targets; b; b &= b - 1)
            if (order[__builtin_ctzll(b)]) return true;
        return false;
    }
    // The targets `side` may take (its own and those of nobody).
    uint64_t eligible(int side) const { return targets & ~only[1 - side]; }
    // The walls of `side` in y: the opponent's free targets, and its own sequence's free
    // targets whose number is beyond its next one.
    uint64_t walls(const Yolah& y, int side) const { return walls(y.free_squares(), side); }
    // The same from the free squares alone.
    uint64_t walls(uint64_t free, int side) const {
        uint64_t w = only[1 - side] & free;
        uint64_t seq = 0;
        int next = 256;
        for (uint64_t b = eligible(side) & free; b; b &= b - 1) {
            const int s = __builtin_ctzll(b);
            if (order[s]) {
                seq |= uint64_t(1) << s;
                if (order[s] < next) next = order[s];
            }
        }
        for (uint64_t b = seq; b; b &= b - 1) {
            const int s = __builtin_ctzll(b);
            if (order[s] > next) w |= uint64_t(1) << s;
        }
        return w;
    }
    // y with the walls of `side` made holes: its moves there are the legal ones of `side`.
    Yolah walled(const Yolah& y, int side) const {
        Yolah c = y;
        const auto [b, w] = y.score();
        c.set_state(y.bitboard(Yolah::BLACK), y.bitboard(Yolah::WHITE), y.empty_bitboard() | walls(y, side), b, w, y.nb_plies());
        return c;
    }
    // The legal moves of the side to move ({Move::none()}: it must pass).
    void moves(const Yolah& y, Yolah::MoveList& ml) const { walled(y, y.current_player()).moves(ml); }
    void moves(const Yolah& y, int side, Yolah::MoveList& ml) const { walled(y, side).moves(uint8_t(side), ml); }
    // Blocked: no free square that is not a wall next to its pieces (a slide starts with a
    // king step onto such a square), with no move generated.
    bool blocked(const Yolah& y, int side) const {
        constexpr uint64_t NOT_A = 0xfefefefefefefefeULL, NOT_H = 0x7f7f7f7f7f7f7f7fULL;
        const uint64_t p = y.bitboard(uint8_t(side));
        const uint64_t row = p | ((p << 1) & NOT_A) | ((p >> 1) & NOT_H);
        return ((row | (row << 8) | (row >> 8)) & y.free_squares() & ~walls(y, side)) == 0;
    }
    bool over(const Yolah& y) const { return blocked(y, Yolah::BLACK) && blocked(y, Yolah::WHITE); }
};

#endif
