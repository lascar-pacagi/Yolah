// The functions of the MicroPlayer called from JavaScript (js/micro-worker.js), and with -DNATIVE a
// program that answers the same requests on the PC, for test.mjs.
#include "micro_player.h"
#include "magic.h"
#include "zobrist.h"
#include <cstdio>
#include <memory>

int max_depth = 56, reached = 0;   // read and written by micro_player.cpp (build.sh)
uint64_t nodes = 0;

static Yolah game;

extern "C" {
void start() {
    static const bool ready = (magic::init(), zobrist::init(), true);
    (void)ready;
    game = Yolah();
}
// A slide; the pass of a side that cannot move is added here, as in js/yolah.js.
void play(int from, int to) {
    game.play(Move(Square(from), Square(to)));
    Yolah::MoveList ml;
    game.moves(ml);
    if (!game.game_over() && ml[0] == Move::none()) game.play(Move::none());
}
// The chosen move: from + 64 × to.
int think(int milliseconds, int depth) {
    max_depth = depth;
    const Move m = MicroPlayer(uint64_t(milliseconds) * 1000).play(game);
    return int(m.from_sq()) + 64 * int(m.to_sq());
}
int last_depth() { return reached; }
double last_nodes() { return double(nodes); }
}

#ifdef NATIVE
int main() {   // "s", "p from to", "t milliseconds depth"
    char c;
    for (int a, b; std::scanf(" %c", &c) == 1;) {
        if (c == 's') start();
        else if (std::scanf("%d %d", &a, &b) != 2) return 1;
        else if (c == 'p') play(a, b);
        else { const int m = think(a, b); std::printf("%d %d %.0f\n", m, last_depth(), last_nodes()); }
    }
}
#endif
