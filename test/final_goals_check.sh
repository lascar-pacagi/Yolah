#!/bin/bash
# final_goals_check.sh — builds and runs test/final_goals_check.cpp: doc/final_goals.cpp
# against player/endgame_solver.cpp and a plain negamax. Arguments: the number of random
# positions of each goal (default 1000), the seed (default 17).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /opt/homebrew/include ] && export CPATH=/opt/homebrew/include   # Boost, on a Mac
mkdir -p app/build
out=app/build/final_goals_check
g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc \
    test/final_goals_check.cpp doc/final_goals.cpp player/endgame_solver.cpp player/points_solver.cpp player/solo_region.cpp \
    game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -pthread -o $out
./$out "${1:-1000}" "${2:-17}"
