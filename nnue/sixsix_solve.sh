#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sixsix_solve.sh — solving Baby Yolah, Yolah on the 6×6 board (a ring of holes around b2-g7, the start
# reproduced inside: Black b2 g7 e4 d5, White b7 g2 d4 e5; test/sixsix_solve_main.cpp).
# The 304 tasks are the positions two plies deep (Black's move, White's reply), one per
# class of symmetric positions, 26 free squares each, Black to move; one array task each,
# one thread, the normal-play solver (win / draw / loss). The status combines what is
# solved by minimax: each Black first move's value, and the start's as soon as it is known.
#
#     bash nnue/sixsix_solve.sh            # on the login node: submits the array
#     bash nnue/sixsix_solve.sh status     # tasks solved, running, the values so far
#     bash nnue/sixsix_solve.sh combine    # the values so far again, with the current solver (combined.txt)
#     bash nnue/sixsix_solve.sh resubmit   # the tasks with no result and not queued (time limit, node failure,
#                                          # maintenance); a value left in task_<i>.tmp is kept first
#     bash nnue/sixsix_solve.sh prioritize # the pending tasks that decide the start's value go first
#     bash nnue/sixsix_solve.sh restrategy # older strategies converted; the solved tasks with no policy, solved again for it
#     bash nnue/sixsix_solve.sh table      # a job: the strategy in one file for the application, baby_yolah.bin, checked (table.log);
#                                          # missing tasks are allowed: the first moves do without them
#     bash nnue/sixsix_solve.sh track [12B,7W…] # the strategy that punishes, for the tasks the program plays
#                                          # (sixsix_solve --top), each for the side it plays there (12B: Black's
#                                          # in task 12): every mistake of the opponent found, and a drawn
#                                          # line won after one; run again, the stopped tasks go on
#
# Estimate (local measures, 2026-12-03, one thread): median nodes 6 M at 20 free squares,
# about 230 M at 22 (36 M to 733 M), ×6 per free square → about 10^10 nodes per task at 26,
# an hour or so each (heavy tail); the 304 tasks, a few hundred CPU hours. Measured on the
# cluster (277 tasks, 2026-12-21): median 66 hours, the longest 182.
# Results: OUT_DIR/results/task_<i>.txt ("i value nodes seconds"), logs in OUT_DIR/logs.
# Each task writes its value to task_<i>.txt as soon as it is known, then its policy,
# OUT_DIR/results/policy_<i>.bin (test/sixsix_solve_main.cpp, Policy): the moves of the side
# that gets the value (the winner, both sides for a draw) down to 16 free squares. After a
# mistake of the opponent in a drawn line, it plays on for the draw; the stage track finds
# these mistakes and plays for the win (tracked_<i>_black.bin, tracked_<i>_white.bin).
# The first two plies come from the values alone (sixsix_solve --top). The tasks started
# before 2026-12-08 wrote an older strategy_<i>.bin or none: restrategy
# solves them again for their policy.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=sixsix
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
SCRIPT="${YOLAH_DIR}/nnue/sixsix_solve.sh"
OUT_DIR="${OUT_DIR:-${HOME}/SixSix}"
NB_TASKS=304                    # ./sixsix_solve --list (checked by each task)
TT_BITS="${TT_BITS:-27}"        # 2^27 entries of 16 bytes: 2 GB
MEM="${MEM:-4G}"
TIME="${TIME:-30-00:00:00}"   # the partition's limit: the hardest tasks pass 7 days (2026-12-13)
CONCURRENT="${CONCURRENT:-200}"
TRACK_TT_BITS="${TRACK_TT_BITS:-30}"          # stage track: 2^30 entries, 16 GB a task...
TRACK_MEM="${TRACK_MEM:-20G}"
TRACK_CONCURRENT="${TRACK_CONCURRENT:-25}"    # ... so few at a time (500 GB in all)
EXCLUDE="${EXCLUDE:-crn01,crn02,crn03,crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2; crn01-03 fail every task in seconds (crn02-03: 2026-12-09, crn01: 2026-12-15 on)
STAGE="${STAGE:-${1:-submit}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/results"

submit() {   # $1: the array indices, $2: REDO (1: solved again for the policy, 2: the policy that
             # punishes), $3: nice, $4: job name
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="$1%${CONCURRENT}" --cpus-per-task=1 --mem="${MEM}" --time="${TIME}" \
        --nice="${3:-0}" --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",TT_BITS="${TT_BITS}",REDO="${2:-0}" \
        --job-name="${4:-sixsix}" --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
}

queued_tasks() {   # $1: job names; the tasks queued or running under them, one per line. -r: one line per
                   # array task (without it, the pending ones come grouped, "3,5-9%200")
    squeue -u "${USER}" -n "$1" -h -r -o "%K"
}

own_build() {   # a build directory per version of the code: building never replaces the program that a task
                # started before is running (its file, removed from another node, could stop it)
    BUILD_DIR="/work/build/$(git -C "${YOLAH_DIR}" rev-parse --short HEAD 2>/dev/null || echo new)_${CPU_TAG}"
}

login_solver() {   # sixsix_solve in the container, for the stages that read the results (on the login node; table: in its job)
    export WORK_DIR="${OUT_DIR}"
    source "${YOLAH_DIR}/nnue/alphazero_common.sh"
    own_build
    SLURM_CPUS_PER_TASK=4 build_alphazero_learn sixsix_solve > /dev/null
}

if [[ "${STAGE}" == "submit" ]]; then
    submit "0-$((NB_TASKS - 1))"
    exit 0
fi

if [[ "${STAGE}" == "resubmit" ]]; then
    # A task stopped during its strategy (older programs: the value written to task_<i>.tmp
    # and moved at the very end) keeps its value.
    for f in "${OUT_DIR}"/results/task_*.tmp; do
        [[ -s "${f}" && ! -s "${f%.tmp}.txt" ]] || continue
        cp "${f}" "${f%.tmp}.txt" && echo "kept the value of ${f##*/}"
    done
    queued=$(queued_tasks sixsix)
    todo=()
    for i in $(seq 0 $((NB_TASKS - 1))); do
        [[ -s "${OUT_DIR}/results/task_${i}.txt" ]] && continue
        grep -qx "${i}" <<< "${queued}" && continue
        todo+=("${i}")
    done
    if [[ ${#todo[@]} -eq 0 ]]; then echo "nothing to resubmit"; exit 0; fi
    echo "resubmitting ${#todo[@]} tasks"
    submit "$(IFS=,; echo "${todo[*]}")"
    exit 0
fi

if [[ "${STAGE}" == "restrategy" ]]; then
    # The older strategy_<i>.bin (2026-12-05 to 12-08) are the same walk: converted to
    # policy_<i>.bin. The tasks solved before any strategy, or whose policy failed: a result,
    # no policy_<i>.bin, not queued (nor running in the main array). Solved again (the table is needed warm), the value written
    # to redo_<i>.txt and checked against task_<i>.txt, the policy to policy_<i>.bin. Job name
    # sixsix_redo, nice 5000: the tasks never solved start first.
    login_solver
    run bash -c "${BUILD_DIR}/sixsix_solve --convert /work/results" | tail -1
    # Not queued: in sixsix_redo or sixsix_track, nor in the main array (a task there writes its
    # value first, then its policy: one with a value and no policy yet may still be writing it).
    queued=$(queued_tasks sixsix,sixsix_redo,sixsix_track)
    todo=()
    for i in $(seq 0 $((NB_TASKS - 1))); do
        [[ -s "${OUT_DIR}/results/task_${i}.txt" ]] || continue
        [[ -s "${OUT_DIR}/results/policy_${i}.bin" ]] && continue
        grep -qx "${i}" <<< "${queued}" && continue
        todo+=("${i}")
    done
    if [[ ${#todo[@]} -eq 0 ]]; then echo "no solved task without its policy"; exit 0; fi
    echo "solving ${#todo[@]} tasks again for their policy"
    submit "$(IFS=,; echo "${todo[*]}")" 1 5000 sixsix_redo
    exit 0
fi

if [[ "${STAGE}" == "combine" ]]; then
    # combined.txt is written by each task at its end, with the solver built when it started:
    # written again here with the current one.
    login_solver
    run bash -c "${BUILD_DIR}/sixsix_solve --combine /work/results/task_*.txt > /work/combined.tmp && mv /work/combined.tmp /work/combined.txt"
    tail -2 "${OUT_DIR}/combined.txt"
    exit 0
fi

if [[ "${STAGE}" == "table" ]]; then
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then   # from the login node: a job, its log in OUT_DIR/table.log
        sbatch -p insa-cpu --exclude="${EXCLUDE}" --cpus-per-task=4 --mem=16G --time=06:00:00 --export=ALL,STAGE=table,OUT_DIR="${OUT_DIR}" \
            --job-name=sixsix_table --output="${OUT_DIR}/table.log" "${SCRIPT}"
        exit 0
    fi
    echo "[$(date '+%F %T')] building the program"
    login_solver
    echo "[$(date '+%F %T')] writing the table, then following it against every move"
    run bash -c "${BUILD_DIR}/sixsix_solve --table /work/results /work/baby_yolah.bin && ${BUILD_DIR}/sixsix_solve --check-table /work/baby_yolah.bin 200"
    ls -l "${OUT_DIR}/baby_yolah.bin"
    exit 0
fi

if [[ "${STAGE}" == "track" ]]; then
    # The policy that punishes: on the tasks the program plays through (sixsix_solve --top: for Black the
    # replies to its first move, for White its reply to each first move), or the list given,
    # policy_<i>.bin is walked again for that side and each reply of the opponent
    # tested: a mistake in a drawn line is then played for the win (sixsix_solve --track-from).
    # The result goes to tracked_<i>_black.bin or _white.bin, policy_<i>.bin is kept; the stage table
    # takes both. Everything found is written at once to the same name + .part: a task
    # stopped (time limit, node failure) goes on from there when this stage is run again.
    # One array: index i for Black's side of task i, NB_TASKS + i for White's.
    # Without a list, the 304 values are needed: one more can change the tasks played.
    list="${2:-}"
    if [[ -n "${list}" && ! "${list}" =~ ^[0-9]+[BW](,[0-9]+[BW])*$ ]]; then echo "track: a list of task numbers, each with its side: 12B,7W"; exit 1; fi
    login_solver
    if [[ -z "${list}" ]]; then
        missing=()
        for i in $(seq 0 $((NB_TASKS - 1))); do
            [[ -s "${OUT_DIR}/results/task_${i}.txt" ]] || missing+=("${i}")
        done
        if [[ ${#missing[@]} -gt 0 ]]; then
            echo "track: not submitted, ${#missing[@]} tasks have no value yet: ${missing[*]}"
            exit 1
        fi
        top=$(run bash -c "${BUILD_DIR}/sixsix_solve --top /work/results")
        tail -3 <<< "${top}"
        list="$(sed -n 's/^tasks Black plays://p' <<< "${top}" | sed -E 's/([0-9]+)/\1B/g') $(sed -n 's/^tasks White plays://p' <<< "${top}" | sed -E 's/([0-9]+)/\1W/g')"
    fi
    queued=$(queued_tasks sixsix_track)
    todo=(); waiting=(); finished=0
    for t in ${list//,/ }; do
        i=${t%?}; side=black; k=${i}
        if [[ "${t}" == *W ]]; then side=white; k=$((NB_TASKS + i)); fi
        if [[ -s "${OUT_DIR}/results/tracked_${i}_${side}.bin" ]]; then finished=$((finished + 1))
        elif grep -qx "${k}" <<< "${queued}"; then continue
        elif [[ -s "${OUT_DIR}/results/policy_${i}.bin" ]]; then todo+=("${k}")
        else waiting+=("${t}"); fi
    done
    echo "${finished} done, ${#todo[@]} to submit, ${#waiting[@]} without their policy yet: ${waiting[*]}"
    [[ ${#todo[@]} -gt 0 ]] || exit 0
    TT_BITS="${TRACK_TT_BITS}" MEM="${TRACK_MEM}" CONCURRENT="${TRACK_CONCURRENT}"
    submit "$(IFS=,; echo "${todo[*]}")" 2 0 sixsix_track
    exit 0
fi

if [[ "${STAGE}" == "prioritize" ]]; then
    # The tasks that decide the start's value (sixsix_solve --open: every one under the Black
    # first moves that can still win, and the missing ones of the first move closest to a
    # proven value) keep nice 0; the other pending tasks get a nice of 10000: Slurm starts them after. Run it
    # again as results come in (a move capped by a draw no longer needs its tasks first). Only the
    # order changes: every task still runs, the optimal policy needs every position's value.
    login_solver
    open=" $(run bash -c "shopt -s nullglob; ${BUILD_DIR}/sixsix_solve --open /work/results/task_*.txt") "
    echo "tasks that decide the start's value: $(wc -w <<< "${open}")"
    first=0; later=0
    while read -r job i; do
        [[ -n "${job}" ]] || continue
        if [[ "${open}" == *" ${i} "* ]]; then nice=0; first=$((first + 1)); else nice=10000; later=$((later + 1)); fi
        scontrol update JobId="${job}" Nice="${nice}" > /dev/null
    done < <(squeue -u "${USER}" -n sixsix -h -t PD -r -o "%i %K" 2>/dev/null || true)
    echo "pending tasks: ${first} first, ${later} after"
    exit 0
fi

if [[ "${STAGE}" == "status" ]]; then
    n=$(find "${OUT_DIR}/results" -name 'task_*.txt' 2>/dev/null | wc -l)   # (ls with no match would stop the script: set -e, pipefail)
    echo "${n} / ${NB_TASKS} tasks solved"
    if (( n > 0 )); then
        cat "${OUT_DIR}"/results/task_*.txt | python3 -c "
import sys
rows = [l.split() for l in sys.stdin if l.strip()]
v = [int(r[1]) for r in rows]; s = sorted(float(r[3]) for r in rows); nodes = sorted(int(r[2]) for r in rows)
print(f'values for Black to move: +1 {v.count(1)}, 0 {v.count(0)}, -1 {v.count(-1)};'
      f' time per task median {s[len(s)//2]/3600:.1f} h, max {s[-1]/3600:.1f} h; nodes median {nodes[len(nodes)//2]:.3g}')
# one line per task: the run that gave its value (the runs stopped, or made again for the policy, are not counted)
print(f'all these tasks: {sum(nodes):.4g} nodes, {sum(s)/3600:.0f} h of one core')"
        [[ -f "${OUT_DIR}/combined.txt" ]] && { echo "--- the tree so far (written by the last task to finish):"; tail -1 "${OUT_DIR}/combined.txt"; echo "    (every Black first move: ${OUT_DIR}/combined.txt)"; }
    fi
    running=$(squeue -u "${USER}" -n sixsix -h -t R 2>/dev/null | wc -l || true)
    pending=$(squeue -u "${USER}" -n sixsix -h -t PD -r 2>/dev/null | wc -l || true)
    echo "tasks running ${running}, pending ${pending}"
    redo_r=$(squeue -u "${USER}" -n sixsix_redo -h -t R 2>/dev/null | wc -l || true)
    redo_p=$(squeue -u "${USER}" -n sixsix_redo -h -t PD -r 2>/dev/null | wc -l || true)
    redo_d=$(find "${OUT_DIR}/results" -name 'redo_*.txt' 2>/dev/null | wc -l)
    npol=$(find "${OUT_DIR}/results" -name 'policy_*.bin' 2>/dev/null | wc -l)
    echo "policies ${npol} / ${NB_TASKS}; solved again for their policy: ${redo_d} done, ${redo_r} running, ${redo_p} pending"
    track_d=$(find "${OUT_DIR}/results" -name 'tracked_*.bin' 2>/dev/null | wc -l)
    track_q=$(squeue -u "${USER}" -n sixsix_track -h -r 2>/dev/null | wc -l || true)
    echo "policies that punish: ${track_d} done, ${track_q} queued or running"
    for f in "${OUT_DIR}"/logs/run_*.out; do   # the running ones: their latest line (every 30 min)
        t=$(grep -o "tracked_[0-9]*_[a-z]*: started" "${f}" 2>/dev/null | head -1 | cut -d: -f1 || true)
        [[ -n "${t}" && -s "${OUT_DIR}/results/${t}.bin.part" ]] && echo "    ${t}: $(grep '^progress:' "${f}" | tail -1)"
    done || true
    grep -l "VALUE MISMATCH" "${OUT_DIR}"/logs/run_*.out 2>/dev/null | sed 's/^/    VALUE MISMATCH in /' || true
    last=$(ls -t "${OUT_DIR}"/logs/run_*.out 2>/dev/null | head -1 || true)
    # the tasks still running: their latest progress line (written every 30 min by sixsix_solve)
    for f in "${OUT_DIR}"/logs/run_*.out; do
        [[ -f "${f}" ]] || continue
        i=$(grep -o "task [0-9]*: node" "${f}" | head -1 | grep -o "[0-9]*" || true)
        [[ -n "${i}" && ! -s "${OUT_DIR}/results/task_${i}.txt" ]] || continue
        grep "^progress:" "${f}" | tail -1 || true
    done | python3 -c "
import sys, re
rows = [l for l in sys.stdin if l.startswith('progress:')]
if rows:
    n = sorted(float(re.search(r'([0-9.e+]+) nodes,', l).group(1)) for l in rows)
    h = max(float(re.search(r', ([0-9.]+) h,', l).group(1)) for l in rows)
    print(f'running tasks with progress: {len(rows)}; nodes so far median {n[len(n)//2]:.3g}, max {n[-1]:.3g}; longest {h:.1f} h')"
    [[ -n "${last}" ]] && { echo "--- the latest log (${last##*/}):"; grep -v "_get_joules_task" "${last}" | tail -3; }   # (that line: Slurm's energy accounting, harmless)
    exit 0
fi

# ── STAGE=run (one array task): build for this CPU, solve one task ──
export WORK_DIR="${OUT_DIR}"                     # /work in the container
source "${YOLAH_DIR}/nnue/alphazero_common.sh"   # SIF, run, build_alphazero_learn, CPU_TAG
own_build
i=${SLURM_ARRAY_TASK_ID:-0}
build_alphazero_learn sixsix_solve
run bash -c "${BUILD_DIR}/sixsix_solve --list | head -1"
echo "[$(date '+%F %T')] task ${i}: node $(hostname), tt 2^${TT_BITS}"
if [[ "${REDO:-0}" == "2" ]]; then   # the policy that punishes (stage track)
    side=black
    if (( i >= NB_TASKS )); then side=white; i=$((i - NB_TASKS)); fi
    echo "tracked_${i}_${side}: started"
    run bash -c "${BUILD_DIR}/sixsix_solve --track-from /work/results/policy_${i}.bin --side ${side} --out /work/results/tracked_${i}_${side}.bin --tt ${TT_BITS}"
    echo "[$(date '+%F %T')] task ${i}, ${side}: done"
    exit 0
fi
if [[ "${REDO:-0}" == "1" ]]; then   # solved again for the policy: the value must not change
    run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --value /work/results/redo_${i}.txt --policy /work/results/policy_${i}.bin --track 0"
    old=$(awk '{print $2}' "${OUT_DIR}/results/task_${i}.txt"); new=$(awk '{print $2}' "${OUT_DIR}/results/redo_${i}.txt")
    if [[ "${old}" != "${new}" ]]; then echo "task ${i}: VALUE MISMATCH, ${old} before, ${new} now"; exit 1; fi
    [[ -s "${OUT_DIR}/results/policy_${i}.bin" ]] || { echo "task ${i}: no policy written"; exit 1; }
    echo "[$(date '+%F %T')] task ${i}: same value ${new}, policy written"
    exit 0
fi
run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --value /work/results/task_${i}.txt --policy /work/results/policy_${i}.bin"
cat "${OUT_DIR}/results/task_${i}.txt"
run bash -c "${BUILD_DIR}/sixsix_solve --combine /work/results/task_*.txt > /work/combined.tmp && mv /work/combined.tmp /work/combined.txt"   # the values so far
echo "[$(date '+%F %T')] task ${i}: done"
