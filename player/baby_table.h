#ifndef BABY_TABLE_H
#define BABY_TABLE_H
// baby_table — the solved strategy of Baby Yolah (Yolah on 6 × 6, test/sixsix_solve_main.cpp),
// in one file that the application reads (models/baby_yolah.bin, written by
// `sixsix_solve --table`).
//
// For each side, the strategy answers every move of the opponent from the start, down to `cut`
// free squares (18): below, NormalPlaySolver finds the exact result at once (BabyStrategy). Its
// move keeps a promise: at least a draw, or the win once the opponent's first moves gave it.
// The opponent's later mistakes above `cut` are not looked for.
//
// The file (little endian):
//   "BABYYOL1", the start (Black, White, holes: 3 × uint64), cut (uint32), the numbers of
//   values and of records (2 × uint32);
//   the values, 9 bytes each: a key, Black's result (int8: +1, 0, −1), for every position two
//   plies deep (Black to move) that is solved;
//   the records, 10 bytes each, by increasing key: a key, then uint16 = from + 64 · to + 4096 · win
//   (win: 1 when the move keeps a win, 0 a draw).
// Four symmetries keep the start, so they keep the results: the key is that of the smallest of
// the four images, and the move is the one of this image.
#include "game.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace baby {

// The symmetry k (0 .. 3: none, half turn, and the two diagonals), on a set of squares, a move.
// Each is its own inverse.
uint64_t sym(uint64_t squares, int k);
Move sym(Move m, int k);

// A class of symmetric positions: the smallest (Black, White, holes) of the four images.
struct Image {
    std::array<uint64_t, 3> bb;
    int k;                   // the symmetry that gives it
};
Image smallest(const Yolah& y);
uint64_t key(const Image& i, int side_to_move);   // 64 bits: two positions of a game never met with the same one (checked by --table)

struct Table {
    struct Value { uint64_t key; int8_t black; };
    struct Record { uint64_t key; uint16_t move; };
    Yolah start;
    int cut = 18;
    std::vector<Value> values;
    std::vector<Record> records;

    void save(const std::string& file) const;     // throw std::runtime_error when they cannot
    void load(const std::string& file);

    struct Answer { Move move; int promise; };    // promise: what the side to move gets at least, 0 or +1
    std::optional<Answer> answer(const Yolah& y) const;
    std::optional<int> value(const Yolah& y) const;   // Black's result, for a position two plies deep
};

}   // namespace baby
#endif
