#!/bin/bash
# final_deck_draft_check.sh — the commented draft, doc/final_deck_draft.cpp, is the one of
# tmp/deck/draft.inc: the same drafts as `deck draft`, number for number (the choices of each
# turn, their games and scores), then the same results of the real games.
# THREADS: every core by default. With the argument "exemple", the draft of the header (about ten minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
out=app/build/final_deck_draft
mkdir -p $out
threads=${THREADS:-$(getconf _NPROCESSORS_ONLN)}
half=$(((threads + 1) / 2))            # the two programs run side by side
omp="-fopenmp"; inc=""
if [ -d /opt/homebrew/include ]; then   # a Mac: as in final_deck_mcts_check.sh
    export CPATH=/opt/homebrew/include:/opt/homebrew/opt/libomp/include
    omp="-Xpreprocessor -fopenmp -L/opt/homebrew/opt/libomp/lib -lomp"; inc="-Iapp/build/_deps/simde-src"
fi
flags="$inc -std=c++20 -O3 -march=native -Igame -Iplayer -Imisc -Innue"
engine="game/game.cpp game/magic.cpp game/zobrist.cpp game/move.cpp player/heuristic.cpp nnue/nnue_persp.cpp"
g++ $flags -w -Itmp/deck tmp/deck/deck.cpp $engine $omp -o $out/deck &
g++ $flags -Idoc -Wall -Wextra doc/final_deck_draft.cpp doc/final_deck_mcts.cpp doc/final_deck_cards.cpp $engine -pthread -o $out/draft
wait $!
if [ "${1:-}" = exemple ]; then
    $out/draft --first 3 --seed 300 --out 89 --draft-games 240 --rounds 8
    exit
fi

compare() {   # name, options of both programs
    local name=$1; shift
    for x in proto games doc; do : > "$out/$name.$x"; done      # both programs add their lines at the end
    $out/deck draft "$@" --ai mctsgemini2,it=300 --prices tmp/deck/cluster/draft_prices.tsv --split-tie 1 --mcts-mem 128 \
        --threads "$half" --dump "$out/$name.proto" --games "$out/$name.games" > /dev/null &
    $out/draft "$@" --play-it 300 --threads "$half" --dump "$out/$name.doc" > "$out/$name.text"
    wait $!
    # the points of A in the real games, draft by draft
    awk '{p[int($1 / 1000)] += $5} END {for (d in p) print d % 1000003, p[d]}' "$out/$name.games" | sort -n > "$out/$name.points_proto"
    awk '/^Draft/ {d = $2} /^Vraies/ && $NF > 0 {print d, $6}' "$out/$name.text" | sort -n > "$out/$name.points_doc"
    for v in proto doc; do sort -n "$out/$name.$v" > "$out/$name.sorted_$v"; done
    for x in sorted points; do
        if [ ! -s "$out/$name.${x}_doc" ] || ! cmp "$out/$name.${x}_proto" "$out/$name.${x}_doc"; then echo "$name: DIFFERENT"; exit 1; fi
    done
    echo "$name: $(wc -l < "$out/$name.doc") drafts and their games, ok"
}
compare full     --n 32 --seed 300 --draft-games 40 --it 10 --levels 4 --rounds 2
compare variants --n 32 --seed 301 --draft-games 30 --it 10 --levels 3 --rounds 2 --credit 15-50 --cap 5-27 --out 20-100
compare cards    --n 32 --seed 302 --draft-games 30 --it 10 --levels 3 --rounds 2 --credit 15-60 --cards 3-8 --out 20-80
