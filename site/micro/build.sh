#!/bin/bash
# The opponent of the site's boards: player/micro_player.cpp made into ../js/micro.mjs and
# ../js/micro.wasm (both in git: the site is built without this script), and the same program
# for the PC, out/micro_native, for test.mjs. Needs Emscripten in ~/emsdk.
# The player itself is not changed: the limit of its depth is added in a copy.
set -euo pipefail
cd "$(dirname "$0")"
Y=../..
mkdir -p out/inc
# misc.h without the network classes (Boost), which this program does not use
sed -e 's/^#include <cstdint>/&\n#include <string>\n#include <vector>/' -e '/#include <boost/d' -e '/^namespace net = /,/^template<typename T, typename U>/{/^template<typename T, typename U>/!d}' $Y/misc/misc.h > out/inc/misc.h
# the depth can be limited, the nodes and the depth reached can be read
sed -e 's/d<57/d<=max_depth/' -e 's/U nd=0;/U\&nd=nodes;nd=0;/' -e 's/if(ST){break;}auto&e=T/if(ST){break;}reached=d;auto\&e=T/' \
    -e 's/^#include "micro_player.h"/&\nextern int max_depth, reached;\nextern uint64_t nodes;/' $Y/player/micro_player.cpp > out/micro_player.cpp
[ "$(grep -c 'max_depth;\|=nodes;\|reached=d;' out/micro_player.cpp)" = 3 ] || { echo "micro_player.cpp has changed: see the sed above"; exit 1; }
src="micro.cpp out/micro_player.cpp $Y/game/game.cpp $Y/game/magic.cpp $Y/game/zobrist.cpp $Y/game/move.cpp"
# no fused multiply-add: the same roundings on both sides
flags="-std=c++20 -O3 -ffp-contract=off -w -Iout/inc -I$Y/game -I$Y/player -I$Y/misc"
g++ $flags -march=native -DNATIVE $src -o out/micro_native &
source ~/emsdk/emsdk_env.sh 2> /dev/null
em++ $flags $src -o ../js/micro.mjs -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,worker,node -sSTACK_SIZE=1MB \
    -sINITIAL_MEMORY=32MB -sALLOW_MEMORY_GROWTH -sEXPORTED_FUNCTIONS=_start,_play,_think,_last_depth,_last_nodes
wait $!
ls -l ../js/micro.wasm ../js/micro.mjs | awk '{print $5, $9}'
