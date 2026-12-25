#!/bin/bash
# final_solver_check.sh — builds and runs test/final_solver_check.cpp: doc/final_solver.cpp
# against the engine's solver (player/endgame_solver.cpp) and a plain negamax.
# Argument: the number of random positions (default 2000).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /opt/homebrew/include ] && export CPATH=/opt/homebrew/include   # Boost, on a Mac
out=app/build/final_solver_check
g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc \
    test/final_solver_check.cpp doc/final_solver.cpp player/endgame_solver.cpp player/points_solver.cpp player/solo_region.cpp \
    game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -pthread -o $out
./$out "${1:-2000}"
