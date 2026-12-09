#ifndef KEY_RULES_H
#define KEY_RULES_H
// key_rules.h — the key pieces of the app's puzzles (goal "keys").
//
// Some pieces are KEY pieces. After every move: if a key piece of the opponent can no longer
// move (no free square next to it), the side that moved wins; else if one of its own key
// pieces can no longer move, it loses. When one move blocks a key piece of each side, the side
// that moved wins. A blocked piece stays blocked (a square never becomes free again), so the
// verdict is final.
//
// A limit (optional): after `left` more plies without a verdict (passes count), the sides
// with key pieces have held. If only one side has key pieces, it wins; if both do, it is a draw.
// (With key pieces on one side and no limit, that side always loses in the end: the game
// ends with every piece blocked.)
//
// The board does not tell the pieces apart: the state follows the squares of the key pieces
// as they move. A search must keep it with the position (KeyState::hash in its table's key).
#include "game.h"
#include "types.h"
#include <cstdint>

struct KeyState {
    uint64_t pieces[2] = {0, 0};   // the squares of the key pieces of BLACK, of WHITE
    int left = -1;                 // plies before the limit; −1: no limit

    bool active() const { return (pieces[0] | pieces[1]) != 0; }
    // The state after `side` plays m: its key piece follows the move, one ply fewer to the limit.
    KeyState after(int side, Move m) const {
        KeyState k = *this;
        if (m != Move::none()) {
            const uint64_t from = uint64_t(1) << m.from_sq();
            if (k.pieces[side] & from) k.pieces[side] ^= from | uint64_t(1) << m.to_sq();
        }
        if (k.left > 0) k.left--;
        return k;
    }
    // Whether one of `pieces` can no longer move: no free square next to it (a move is a
    // slide over free squares, its first step is next to the piece).
    static bool any_blocked(uint64_t pieces, uint64_t free) {
        for (uint64_t b = pieces; b; b &= b - 1)
            if ((shift_all_directions(b & -b) & free) == 0) return true;
        return false;
    }
    // The verdict of the rule after a move of `mover` (this: the state after it, y: the
    // position after it): +1 the mover wins, −1 it loses, 0 neither.
    int verdict(const Yolah& y, int mover) const {
        const uint64_t free = y.free_squares();
        if (any_blocked(pieces[1 - mover], free)) return 1;
        if (any_blocked(pieces[mover], free)) return -1;
        return 0;
    }
    // The value for `side` at the limit (left == 0, no verdict): +1, 0 or −1.
    int at_limit(int side) const { return int(pieces[side] != 0) - int(pieces[1 - side] != 0); }
    // The end after a move of `mover` (this: the state after it, y: the position after it):
    // true and the value for the mover (the rule's verdict, else the limit), or false.
    bool ends(const Yolah& y, int mover, int& value) const {
        value = verdict(y, mover);
        if (value) return true;
        if (left == 0) { value = at_limit(mover); return true; }
        return false;
    }
    // Xored into a position's hash: the key pieces and the plies left.
    uint64_t hash() const {
        auto mix = [](uint64_t x) {   // splitmix64's finalizer
            x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27; x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        return mix(pieces[0] + 0x9e3779b97f4a7c15ULL) ^ mix(pieces[1] + 0x632be59bd9b4e019ULL) ^ mix(uint64_t(left + 2) * 0x8cb92ba72f3d8dd7ULL);
    }
};

#endif
