#!/bin/bash
# final_deck_check.sh — checks doc/final_deck.cpp, the commented copy of the deck builder
# prototype (tmp/deck/deck.cpp): without their comments the two files are the same code,
# and built from them the two programs give the same output (random games with random
# hands, games and duels of the AI with both evaluations, hidden hands, profiles).
# Argument: the number of random games of `check` (default 1000). About a minute.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

# 1. the same code: the two files after the preprocessor has removed the comments
strip() { g++ -fpreprocessed -dD -E -P "$1" | tr -s ' \t\n' ' '; }
a=$(strip tmp/deck/deck.cpp); b=$(strip doc/final_deck.cpp)
if [ ${#a} -lt 10000 ] || [ "$a" != "$b" ]; then
    echo "the code differs (comments aside)"; exit 1
fi
echo "same code: ok"

# 2. the same output
build() {
    g++ -std=c++20 -O2 -march=native -fopenmp -Igame -Iplayer -Imisc -Innue "$1" \
        game/game.cpp game/magic.cpp game/zobrist.cpp game/move.cpp player/heuristic.cpp \
        nnue/nnue_persp.cpp -o "$2"
}
build tmp/deck/deck.cpp "$dir/deck" &
build doc/final_deck.cpp "$dir/final" &
wait
net=models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt
runs=(
    "check --n ${1:-1000} --seed 3"
    "game --black 10,48,112 --white 15,28,103 --seed 5"
    "game --black 7,93 --white 70,99 --seed 6 --hidden 1 --eval nnue --net $net"
    "solo --cards 7,15,26,110 --n 6 --depth 2 --seed 11"
    "solo --cards 15,48 --n 6 --depth 2 --seed 11 --eval nnue --net $net --profile 15:0.5:5,48:0.5:10"
    "duel --a 1,10 --b 28,103 --n 6 --depth 2 --seed 21 --hidden 1"
)
for r in "${runs[@]}"; do
    # shellcheck disable=SC2086
    a=$("$dir/deck" $r --threads 4 | sed 's/([0-9.]* s)//')
    # shellcheck disable=SC2086
    b=$("$dir/final" $r --threads 4 | sed 's/([0-9.]* s)//')
    if [ "$a" != "$b" ]; then echo "different output: $r"; diff <(echo "$a") <(echo "$b") | head; exit 1; fi
    echo "same output: ${r%% --net*}"
done
echo "ok"
