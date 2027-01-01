#!/usr/bin/env bash
# The deck builder campaign on the cluster (SLURM job arrays, one task per line of
# cluster/manifests/<phase>.tsv, see plan.py). From a login node:
#
#     bash cluster/run.sh submit a        # submits the tasks of a phase not yet done
#     bash cluster/run.sh status [a]      # done / running / pending / missing
#     bash cluster/run.sh resubmit a      # the tasks with no result and not queued
#     DRY_RUN=1 bash cluster/run.sh submit a
#
# Each task compiles the prototype for the node (-march=x86-64-v3, the nodes differ),
# runs it on 8 cores and writes cluster/results/<phase>/<id>.txt, ending with
# "# STATUS=OK". The engine's sources and dev's network come from the repository (read only).
set -euo pipefail
# under SLURM the script runs from a copy in the spool directory: its place comes from submit
HERE="${DECK_CLUSTER:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ROOT="$(dirname "$HERE")"
YOLAH_DIR="${YOLAH_DIR:-$(cd "$ROOT/../.." && pwd)}"   # the repository (tmp/deck is inside it)
PARTITION="${PARTITION:-insa-cpu}"
CPUS=8
EXCLUDE="${EXCLUDE:-crn01,crn02,crn03,crn04,crn05,crn06,crn07,crn13,crn14,crn15}"
MEM="${MEM:-4G}"
CONCURRENT="${CONCURRENT:-100}"

time_limit() {   # measured locally: d3 ~ 8 min, d4 ~ 1 h per 1000 openings (8 cores), heavy tail
    case "$1" in
        a) echo "1-00:00:00" ;;
        m|m2|decks|draft) echo "1-00:00:00" ;;   # draft: under an hour, but for the hands with Cibles
        conv|decks3) echo "2-00:00:00" ;;
        pilot3|drafts) echo "5-00:00:00" ;;
        decks2) echo "1-12:00:00" ;;   # decks took 11 h a task, 18 h at most
        *) echo "12:00:00" ;;
    esac
}

memory() {
    case "$1" in
        pilot3|drafts) echo "${MEM_M:-96G}" ;;   # a draft per core, its tree about 6 GB with 8 cards
        m*|ai*|decks*|draft|conv) echo "${MEM_M:-16G}" ;;
        *) echo "$MEM" ;;
    esac
}

tasks_todo() {   # the ids of a phase with no finished result
    local phase=$1
    while IFS=$'\t' read -r id label args; do
        grep -qs '^# STATUS=OK$' "$HERE/results/$phase/$id.txt" || echo "$id"
    done < "$HERE/manifests/$phase.tsv"
}

queued() {   # the ids of a phase in the queue (running or pending)
    squeue -h -r -u "$USER" -n "deck_$1" -o "%K" 2>/dev/null | grep -E '^[0-9]+$' || true
}

ranges() {   # 1 2 3 5 → 1-3,5
    awk 'BEGIN{s=-1} {if (s<0){s=$1;e=$1} else if ($1==e+1){e=$1} else {printf "%s%s", sep, (s==e?s:s"-"e); sep=","; s=$1; e=$1}}
         END{if (s>=0) printf "%s%s", sep, (s==e?s:s"-"e); print ""}'
}

submit() {
    local phase=$1 ids=$2
    [ -z "$ids" ] && { echo "$phase: nothing to submit"; return; }
    mkdir -p "$HERE/results/$phase" "$HERE/logs/$phase"
    local cmd=(sbatch --job-name="deck_$phase" --partition="$PARTITION" --cpus-per-task=$CPUS --mem="$(memory "$phase")"
               --exclude="$EXCLUDE" --time="$(time_limit "$phase")" --array="$ids%$CONCURRENT"
               --output="$HERE/logs/$phase/%a.out" --export="ALL,YOLAH_DIR=$YOLAH_DIR,DECK_CLUSTER=$HERE"
               "$HERE/run.sh" worker "$phase")
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
}

case "${1:-}" in
submit)
    phase=${2:?phase}
    [ -f "$HERE/manifests/$phase.tsv" ] || python3 "$HERE/plan.py" "$phase"
    submit "$phase" "$(tasks_todo "$phase" | ranges)" ;;
resubmit)
    phase=${2:?phase}
    q=$(queued "$phase")
    submit "$phase" "$(tasks_todo "$phase" | grep -vxF -f <(echo "$q") | ranges)" ;;
status)
    for phase in ${2:-a ar tp tpb b b2 b3 c d pilot m m2 ai ai2 ai3 decks decks2 draft conv decks3 pilot3 drafts}; do
        m="$HERE/manifests/$phase.tsv"
        [ -f "$m" ] || continue
        total=$(wc -l < "$m")
        todo=$(tasks_todo "$phase" | wc -l)
        run=$(squeue -h -r -u "$USER" -n "deck_$phase" -t R 2>/dev/null | wc -l || true)
        pend=$(squeue -h -r -u "$USER" -n "deck_$phase" -t PD 2>/dev/null | wc -l || true)
        echo "$phase: $((total - todo))/$total done, $run running, $pend pending, $((todo - run - pend)) to resubmit"
    done ;;
worker)
    phase=${2:?phase}
    id=${SLURM_ARRAY_TASK_ID:?}
    line=$(awk -F'\t' -v i="$id" '$1 == i' "$HERE/manifests/$phase.tsv")
    label=$(cut -f2 <<< "$line"); args=$(cut -f3 <<< "$line")
    args=${args//@HERE/$HERE}
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/deck_XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    cp "$ROOT/deck.cpp" "$ROOT/guide.inc" "$ROOT/mcts_gemini.inc" "$ROOT/draft.inc" "$ROOT/build.sh" "$tmp/"
    Y="$YOLAH_DIR" ARCH=x86-64-v3 OUT="$tmp/deck" sh "$tmp/build.sh"
    mkdir -p "$HERE/results/$phase"
    out="$HERE/results/$phase/$id.txt"
    rm -f "$HERE/results/$phase/$id.tsv"   # the result of each opening (--dump), for paired comparisons
    rm -f "$HERE/results/$phase/$id.games"   # one line per game (--games)
    {
        echo "# $label"
        echo "# $args"
        echo "# node $(hostname), $(date -Is)"
        # shellcheck disable=SC2086
        start=$SECONDS
        "$tmp/deck" $args --threads $CPUS --dump "$HERE/results/$phase/$id.tsv" --games "$HERE/results/$phase/$id.games" --net "$YOLAH_DIR/models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt" 2>&1
        echo "# $((SECONDS - start)) s"
        echo "# STATUS=OK"
    } > "$out.tmp"
    mv "$out.tmp" "$out" ;;
*)
    sed -n 2,12p "$0" ;;
esac
