#!/bin/bash
# final_points_check.sh — builds and runs test/final_points_check.cpp: doc/final_points.cpp
# against player/points_solver.cpp and a plain negamax. Arguments: the number of random
# positions (default 1000), the seed (default 17).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /opt/homebrew/include ] && export CPATH=/opt/homebrew/include   # Boost, on a Mac
out=app/build/final_points_check
g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc \
    test/final_points_check.cpp doc/final_points.cpp player/points_solver.cpp player/solo_region.cpp \
    game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -pthread -o $out
./$out "${1:-1000}" "${2:-17}"
