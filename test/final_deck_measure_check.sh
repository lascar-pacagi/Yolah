#!/bin/bash
# final_deck_measure_check.sh — the commented measure of the cards is the one of tmp/deck:
#   doc/final_deck_games.cpp     the same games, line for line, as `deck decks`
#   doc/final_deck_strength.py   the same tables as tmp/deck/cluster/strength.py
#   doc/final_deck_guide.py      the same weights as tmp/deck/cluster/fit_guide.py
# About a minute. Needs numpy. THREADS: 6 by default.
set -euo pipefail
cd "$(dirname "$0")/.."
out=app/build/final_deck_measure
mkdir -p $out
threads=${THREADS:-6}
omp="-fopenmp"; lib="-fopenmp"; inc=""
if [ -d /opt/homebrew/include ]; then   # a Mac: as in final_deck_mcts_check.sh
    export CPATH=/opt/homebrew/include:/opt/homebrew/opt/libomp/include
    omp="-Xpreprocessor -fopenmp"; lib="-L/opt/homebrew/opt/libomp/lib -lomp"; inc="-Iapp/build/_deps/simde-src"
fi
flags="$inc -std=c++20 -O3 -march=native -Igame -Iplayer -Imisc -Innue"
engine="game/game.cpp game/magic.cpp game/zobrist.cpp game/move.cpp player/heuristic.cpp nnue/nnue_persp.cpp"
g++ $flags -Itmp/deck $omp tmp/deck/deck.cpp $engine $lib -o $out/deck &
g++ $flags -Idoc -Wall -Wextra doc/final_deck_games.cpp doc/final_deck_mcts.cpp doc/final_deck_cards.cpp $engine -pthread -o $out/games
wait $!
net=models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt

same() { if cmp -s "$2" "$3"; then echo "$1: ok"; else echo "$1: DIFFERENT ($2, $3)"; exit 1; fi; }
games() {   # name, pairs, first, iterations, ban: the first nine columns, in the order of the seeds
    : > "$out/$1_proto.games"           # the prototype adds its lines at the end of the file
    $out/deck decks --ai "mctsgemini2,it=$4" --ban "$5" --n "$2" --first "$3" --seed 77 --mcts-mem 128 --split-tie 1 \
        --threads "$threads" --net $net --games "$out/$1_proto.games" > /dev/null
    $out/games --n "$2" --first "$3" --it "$4" --ban "$5" --threads "$threads" > "$out/$1_doc.games"
    for v in proto doc; do cut -f1-9 "$out/$1_$v.games" | sort -s -n -k1,1 > "$out/$1_$v.txt"; done
    same "games, $(($2 * 2)) at $4 iterations a move" "$out/$1_proto.txt" "$out/$1_doc.txt"
}
games few 30 7500 1000 78,79
games many 1500 0 20 78,79

python3 tmp/deck/cluster/strength.py $out/many_doc.games > $out/strength_proto.txt
python3 doc/final_deck_strength.py $out/many_doc.games > $out/strength_doc.txt
same "strengths" $out/strength_proto.txt $out/strength_doc.txt

$out/deck imitate --depth 2 --n 40 --seed 5000 --threads "$threads" --net $net --dump $out/imitate.txt > /dev/null
python3 tmp/deck/cluster/fit_guide.py $out/imitate.txt > $out/guide_proto.txt
python3 doc/final_deck_guide.py $out/imitate.txt > $out/guide_doc.txt
same "weights of the guide" $out/guide_proto.txt $out/guide_doc.txt
