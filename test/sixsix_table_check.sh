#!/bin/bash
# sixsix_table_check.sh — the table of the Baby Yolah strategy, from the tasks to the application's file,
# on small games: the start is replaced by the position after 10 random moves (SEEDS: 12 a win, 14 a
# draw). Every task is solved with its policy, the table written, then followed against every move of
# the opponent (sixsix_solve --check-table). Then, on the tasks each side plays, the policies that punish:
# stopped on the way and taken up again, and no mistake of the opponent may be left unseen in the table.
# And once more with three policies missing. About a minute.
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
    $SOLVE --from 10 "$seed" --top "$d" | sed -n 's/^tasks \(Black\|White\) plays://p' > "$d/played"
    { sed -n 1p "$d/played" | xargs -n1 | sed 's/$/ black/'; sed -n 2p "$d/played" | xargs -n1 | sed 's/$/ white/'; } > "$d/sides"
    track() { xargs -P "$(getconf _NPROCESSORS_ONLN)" -L1 bash -c "timeout $1 $SOLVE --track-from $d/policy_\$0.bin --side \$1 --out $d/tracked_\$0_\$1.bin --stop 12 --tt 18 > /dev/null || [ $1 = 0.2 ]" < "$d/sides"; }
    track 0.2
    echo "$(ls "$d" | grep -c "part$" || true) of $(wc -l < "$d/sides") stopped on the way"
    track 600
    $SOLVE --from 10 "$seed" --table "$d" "$d/punishes.bin" --cut 12
    $SOLVE --check-table "$d/punishes.bin" 1000 --exact | tee "$d/exact.txt"
    [ "$(grep -c "    0 positions worth more than their promise" "$d/exact.txt")" = 2 ]
    rm "$d"/policy_{3,17,40}.bin "$d"/tracked_*
    $SOLVE --from 10 "$seed" --table "$d" "$d/partial.bin" --cut 12
    $SOLVE --check-table "$d/partial.bin" 200
done
echo "baby table: ok"
