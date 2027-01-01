#!/bin/bash
# final_solver_player_check.sh — builds and runs test/final_solver_player_check.cpp:
# doc/final_solver_player.cpp against player/solver_player.cpp and a plain negamax.
# Arguments: the number of random positions of each goal (default 400), the seed (default 17).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /opt/homebrew/include ] && export CPATH=/opt/homebrew/include   # Boost, on a Mac
mkdir -p app/build
out=app/build/final_solver_player_check
g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc \
    test/final_solver_player_check.cpp doc/final_solver_player.cpp doc/final_goals.cpp doc/final_points.cpp \
    player/solver_player.cpp player/endgame_solver.cpp player/points_solver.cpp player/solo_region.cpp \
    game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -pthread -o $out
./$out "${1:-400}" "${2:-17}"
