#!/bin/sh
# Builds the prototype from the engine's sources of this repository (read only).
# ARCH: -march value (native by default; x86-64-v3 on the cluster's mixed nodes).
Y=${Y:-$(cd "$(dirname "$0")/../.." && pwd)}
ARCH=${ARCH:-native}
OUT=${OUT:-deck}
cd "$(dirname "$0")"
g++ -std=c++20 -O3 -march=$ARCH -fopenmp -I$Y/game -I$Y/player -I$Y/misc -I$Y/nnue -I. deck.cpp \
    $Y/game/game.cpp $Y/game/magic.cpp $Y/game/zobrist.cpp $Y/game/move.cpp $Y/player/heuristic.cpp \
    $Y/nnue/nnue_persp.cpp -o $OUT
