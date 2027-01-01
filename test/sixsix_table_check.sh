#!/bin/bash
# sixsix_table_check.sh — the table of the Baby Yolah strategy, from the tasks to the application's file,
# on small games: the start is replaced by the position after 10 random moves (SEEDS: 12 a win, 14 a
# draw). Every task is solved with its policy, the table written, then followed against every move of
# the opponent (sixsix_solve --check-table); and once more with three policies missing. About a minute.
#   SOLVE: the program (build/sixsix_solve), OUT: where the files go
set -euo pipefail
cd "$(dirname "$0")/.."
SOLVE=${SOLVE:-build/sixsix_solve}
OUT=${OUT:-app/build/baby_table}
for seed in ${SEEDS:-12 14}; do
    d=$OUT/$seed; rm -rf "$d"; mkdir -p "$d"
    n=$($SOLVE --from 10 "$seed" --list | grep -o "[0-9]* tasks" | cut -d' ' -f1)
    seq 0 $((n - 1)) | xargs -P "$(getconf _NPROCESSORS_ONLN)" -I{} "$SOLVE" --from 10 "$seed" --task {} --tt 18 --stop 10 \
        --value "$d/task_{}.txt" --policy "$d/policy_{}.bin" > /dev/null
    $SOLVE --from 10 "$seed" --combine "$d"/task_*.txt | tail -1
    $SOLVE --from 10 "$seed" --table "$d" "$d/table.bin" --cut 12
    $SOLVE --check-table "$d/table.bin" 1000
    rm "$d"/policy_{3,17,40}.bin
    $SOLVE --from 10 "$seed" --table "$d" "$d/partial.bin" --cut 12
    $SOLVE --check-table "$d/partial.bin" 200
done
echo "baby table: ok"
