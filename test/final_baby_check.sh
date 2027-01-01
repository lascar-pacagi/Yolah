#!/bin/bash
# final_baby_check.sh — builds and runs test/final_baby_check.cpp: doc/final_baby.cpp against
# player/normal_play_solver.cpp (values and node counts), the Baby Yolah tree and its
# combination. Argument: positions per size (default 20).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d /opt/homebrew/include ] && export CPATH=/opt/homebrew/include   # Boost, on a Mac
out=app/build/final_baby_check
g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc -Idoc \
    test/final_baby_check.cpp doc/final_baby.cpp doc/final_retro.cpp player/normal_play_solver.cpp player/solo_region.cpp player/baby_table.cpp player/baby_strategy.cpp \
    game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp misc/misc.cpp -pthread -o $out
./$out "${1:-20}"
