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
#     bash nnue/sixsix_solve.sh track [I,J…] # the tasks the program plays (sixsix_solve --top), solved again
#                                          # with the opponent's mistakes followed (a drawn line won after one);
#                                          # refused while a value is missing or one of them is still queued
#
# Estimate (local measures, 2026-12-03, one thread): median nodes 6 M at 20 free squares,
# about 230 M at 22 (36 M to 733 M), ×6 per free square → about 10^10 nodes per task at 26,
# an hour or so each (heavy tail); the 304 tasks, a few hundred CPU hours. Measured on the
# cluster (277 tasks, 2026-12-21): median 66 hours, the longest 182.
# Results: OUT_DIR/results/task_<i>.txt ("i value nodes seconds"), logs in OUT_DIR/logs.
# Each task writes its value to task_<i>.txt as soon as it is known, then its policy,
# OUT_DIR/results/policy_<i>.bin (test/sixsix_solve_main.cpp, Policy): the moves of the side
# that gets the value (the winner, both sides for a draw) down to 16 free squares, the
# opponent's mistakes followed (a drawn line where the opponent errs is played for the win).
# The first two plies come from the values alone (sixsix_solve --top). The tasks started
# before 2026-12-08 wrote an older strategy_<i>.bin (mistakes not followed) or none: restrategy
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
EXCLUDE="${EXCLUDE:-crn01,crn02,crn03,crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2; crn01-03 fail every task in seconds (crn02-03: 2026-12-09, crn01: 2026-12-15 on)
STAGE="${STAGE:-${1:-submit}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/results"

submit() {   # $1: the array indices, $2: REDO (1: solved again for the policy, 2: for the policy with
             # the mistakes followed), $3: nice, $4: job name
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="$1%${CONCURRENT}" --cpus-per-task=1 --mem="${MEM}" --time="${TIME}" \
        --nice="${3:-0}" --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",TT_BITS="${TT_BITS}",REDO="${2:-0}" \
        --job-name="${4:-sixsix}" --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
}

queued_tasks() {   # $1: job names; the tasks queued or running under them, one per line. -r: one line per
                   # array task (without it, the pending ones come grouped, "3,5-9%200")
    squeue -u "${USER}" -n "$1" -h -r -o "%K"
}

login_solver() {   # sixsix_solve on the login node (in the container), for the stages that read the results
    export WORK_DIR="${OUT_DIR}"
    source "${YOLAH_DIR}/nnue/alphazero_common.sh"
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

if [[ "${STAGE}" == "track" ]]; then
    # The tasks the program plays through (sixsix_solve --top: the replies to Black's first
    # move, White's reply to each first move), or the list given: solved again with the
    # opponent's mistakes followed at 22 free squares and fewer (a drawn line where the
    # opponent errs is then played for the win). It costs some six solves per drawn task,
    # nothing more for a won one: kept to these tasks. The value goes to tracked_<i>.txt
    # (checked), the policy replaces policy_<i>.bin. Job name sixsix_track.
    # Refused when a value is missing (without a list, all 304 are needed: one more value can
    # change the first move or a reply, so the tasks played), or when a task chosen is still
    # queued or running: the two would write the same policy_<i>.bin.tmp.
    list="${2:-}"
    if [[ -n "${list}" && ! "${list}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then echo "track: a list of task numbers, I,J,K"; exit 1; fi
    need="${list//,/ }"
    missing=()
    for i in ${need:-$(seq 0 $((NB_TASKS - 1)))}; do
        [[ -s "${OUT_DIR}/results/task_${i}.txt" ]] || missing+=("${i}")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "track: not submitted, ${#missing[@]} tasks have no value yet: ${missing[*]}"
        exit 1
    fi
    login_solver
    if [[ -z "${list}" ]]; then
        run bash -c "${BUILD_DIR}/sixsix_solve --top /work/results" | tail -2
        list=$(run bash -c "${BUILD_DIR}/sixsix_solve --top /work/results" | grep '^tasks played:' | cut -d: -f2 | xargs | tr ' ' ',')
    fi
    if [[ -z "${list}" ]]; then echo "no task to track yet"; exit 0; fi
    queued=$(queued_tasks sixsix,sixsix_redo,sixsix_track)
    busy=()
    for i in ${list//,/ }; do
        if grep -qx "${i}" <<< "${queued}"; then busy+=("${i}"); fi
    done
    if [[ ${#busy[@]} -gt 0 ]]; then
        echo "track: not submitted, ${#busy[@]} of the tasks are still queued or running: ${busy[*]}"
        echo "wait for them, or give the list without them: track I,J,..."
        exit 1
    fi
    echo "solving again, the mistakes followed: ${list}"
    submit "${list}" 2 0 sixsix_track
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
      f' time per task median {s[len(s)//2]/3600:.1f} h, max {s[-1]/3600:.1f} h; nodes median {nodes[len(nodes)//2]:.3g}')"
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
    track_d=$(find "${OUT_DIR}/results" -name 'tracked_*.txt' 2>/dev/null | wc -l)
    track_q=$(squeue -u "${USER}" -n sixsix_track -h -r 2>/dev/null | wc -l || true)
    echo "policies with the mistakes followed: ${track_d} done, ${track_q} queued or running"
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
i=${SLURM_ARRAY_TASK_ID:-0}
build_alphazero_learn sixsix_solve
run bash -c "${BUILD_DIR}/sixsix_solve --list | head -1"
echo "[$(date '+%F %T')] task ${i}: node $(hostname), tt 2^${TT_BITS}"
if [[ "${REDO:-0}" != "0" ]]; then   # solved again for the policy: the value must not change
    if [[ "${REDO}" == "2" ]]; then name=tracked; track=22; else name=redo; track=0; fi
    run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --value /work/results/${name}_${i}.txt --policy /work/results/policy_${i}.bin --track ${track}"
    old=$(awk '{print $2}' "${OUT_DIR}/results/task_${i}.txt"); new=$(awk '{print $2}' "${OUT_DIR}/results/${name}_${i}.txt")
    if [[ "${old}" != "${new}" ]]; then echo "task ${i}: VALUE MISMATCH, ${old} before, ${new} now"; exit 1; fi
    [[ -s "${OUT_DIR}/results/policy_${i}.bin" ]] || { echo "task ${i}: no policy written"; exit 1; }
    echo "[$(date '+%F %T')] task ${i}: same value ${new}, policy written"
    exit 0
fi
run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --value /work/results/task_${i}.txt --policy /work/results/policy_${i}.bin"
cat "${OUT_DIR}/results/task_${i}.txt"
run bash -c "${BUILD_DIR}/sixsix_solve --combine /work/results/task_*.txt > /work/combined.tmp && mv /work/combined.tmp /work/combined.txt"   # the values so far
echo "[$(date '+%F %T')] task ${i}: done"
