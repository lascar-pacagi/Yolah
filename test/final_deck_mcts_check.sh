#!/bin/bash
# final_deck_mcts_check.sh — builds and runs test/final_deck_mcts_check.cpp:
# doc/final_deck_mcts.cpp and doc/final_deck_cards.cpp against tmp/deck/deck.cpp.
# Arguments: the number of random games (default 60, about a minute), the seed (default 1);
# or "exemple", the search and the game of the example of doc/final_deck_mcts.h.
# EXTRA="-ffp-contract=off": no fused multiply-add, as in a browser (test/deck_ai_tree_check.mjs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p app/build
out=app/build/final_deck_mcts_check${EXTRA:+_extra}
omp="-fopenmp"; lib="-fopenmp"; inc=""
if [ -d /opt/homebrew/include ]; then   # a Mac: Boost and OpenMP from Homebrew, SIMDe from the application's build
    export CPATH=/opt/homebrew/include:/opt/homebrew/opt/libomp/include
    omp="-Xpreprocessor -fopenmp"; lib="-L/opt/homebrew/opt/libomp/lib -lomp"; inc="-Iapp/build/_deps/simde-src"
fi
flags="$inc -std=c++20 -O3 -march=native ${EXTRA:-} -Igame -Iplayer -Imisc -Innue -Idoc -Itmp/deck"
g++ $flags -Wno-unused-function $omp -c test/final_deck_mcts_check.cpp -o $out.o &
g++ $flags -Wall -Wextra -c doc/final_deck_mcts.cpp -o $out.player.o
g++ $flags -Wall -Wextra -c doc/final_deck_cards.cpp -o $out.cards.o
wait $!
g++ $out.o $out.player.o $out.cards.o $inc -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Innue \
    game/game.cpp game/magic.cpp game/zobrist.cpp game/move.cpp player/heuristic.cpp nnue/nnue_persp.cpp $lib -o $out
OMP_NUM_THREADS=1 ./$out "$@"
