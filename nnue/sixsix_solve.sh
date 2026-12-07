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
#     bash nnue/sixsix_solve.sh resubmit   # the tasks with no result and not queued (time limit, node failure)
#     bash nnue/sixsix_solve.sh prioritize # the pending tasks that decide whether Black wins go first
#     bash nnue/sixsix_solve.sh restrategy # the solved tasks with no strategy, solved again for it
#
# Estimate (local measures, 2026-12-03, one thread): median nodes 6 M at 20 free squares,
# about 230 M at 22 (36 M to 733 M), ×6 per free square → about 10^10 nodes per task at 26,
# an hour or so each (heavy tail); the 304 tasks, a few hundred CPU hours.
# Results: OUT_DIR/results/task_<i>.txt ("i value nodes seconds"), logs in OUT_DIR/logs.
# Each task then writes its strategy, OUT_DIR/results/strategy_<i>.bin (the proof tree down to
# 16 free squares: test/sixsix_solve_main.cpp, Strategy); the tasks solved before 2026-12-05
# have none (their table is gone): to be extracted again, along the winning strategy only.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=sixsix
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
SCRIPT="${YOLAH_DIR}/nnue/sixsix_solve.sh"
OUT_DIR="${OUT_DIR:-${HOME}/SixSix}"
NB_TASKS=304                    # ./sixsix_solve --list (checked by each task)
TT_BITS="${TT_BITS:-27}"        # 2^27 entries of 16 bytes: 2 GB
MEM="${MEM:-4G}"
TIME="${TIME:-7-00:00:00}"
CONCURRENT="${CONCURRENT:-200}"
EXCLUDE="${EXCLUDE:-crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2
STAGE="${STAGE:-${1:-submit}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/results"

submit() {   # $1: the array indices, $2: REDO (1: solved again for the strategy), $3: nice, $4: job name
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="$1%${CONCURRENT}" --cpus-per-task=1 --mem="${MEM}" --time="${TIME}" \
        --nice="${3:-0}" --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",TT_BITS="${TT_BITS}",REDO="${2:-0}" \
        --job-name="${4:-sixsix}" --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
}

if [[ "${STAGE}" == "submit" ]]; then
    submit "0-$((NB_TASKS - 1))"
    exit 0
fi

if [[ "${STAGE}" == "resubmit" ]]; then
    queued=$(squeue -u "${USER}" -n sixsix -h -o "%K" 2>/dev/null | tr ',' '\n' || true)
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
    # The tasks solved before the strategy existed (2026-12-05), or whose strategy failed: a
    # result, no strategy_<i>.bin, not queued. Solved again (the table is needed warm), the
    # value written to redo_<i>.txt and checked against task_<i>.txt, the strategy to
    # strategy_<i>.bin. Job name sixsix_redo, nice 5000: the tasks never solved start first.
    queued=$(squeue -u "${USER}" -n sixsix_redo -h -o "%K" 2>/dev/null | tr ',' '\n' || true)
    todo=()
    for i in $(seq 0 $((NB_TASKS - 1))); do
        [[ -s "${OUT_DIR}/results/task_${i}.txt" ]] || continue
        [[ -s "${OUT_DIR}/results/strategy_${i}.bin" ]] && continue
        grep -qx "${i}" <<< "${queued}" && continue
        todo+=("${i}")
    done
    if [[ ${#todo[@]} -eq 0 ]]; then echo "no solved task without its strategy"; exit 0; fi
    echo "solving ${#todo[@]} tasks again for their strategy"
    submit "$(IFS=,; echo "${todo[*]}")" 1 5000 sixsix_redo
    exit 0
fi

if [[ "${STAGE}" == "prioritize" ]]; then
    # The tasks still open under the Black first moves that can still win (sixsix_solve --open)
    # keep nice 0; the other pending tasks get a nice of 10000: Slurm starts them after. Run it
    # again as results come in (a move capped by a draw no longer needs its tasks first). Only the
    # order changes: every task still runs, the optimal policy needs every position's value.
    export WORK_DIR="${OUT_DIR}"
    source "${YOLAH_DIR}/nnue/alphazero_common.sh"
    SLURM_CPUS_PER_TASK=4 build_alphazero_learn sixsix_solve > /dev/null
    open=" $(run bash -c "shopt -s nullglob; ${BUILD_DIR}/sixsix_solve --open /work/results/task_*.txt") "
    echo "open tasks under the moves that can still win: $(wc -w <<< "${open}")"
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
    nstrat=$(find "${OUT_DIR}/results" -name 'strategy_*.bin' 2>/dev/null | wc -l)
    echo "strategies ${nstrat} / ${NB_TASKS}; solved again for their strategy: ${redo_d} done, ${redo_r} running, ${redo_p} pending"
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
if [[ "${REDO:-0}" == "1" ]]; then   # solved again for the strategy: the value must not change
    rm -f "${OUT_DIR}/results/redo_${i}.tmp"
    run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --out /work/results/redo_${i}.tmp --strategy /work/results/strategy_${i}.bin && mv /work/results/redo_${i}.tmp /work/results/redo_${i}.txt"
    old=$(awk '{print $2}' "${OUT_DIR}/results/task_${i}.txt"); new=$(awk '{print $2}' "${OUT_DIR}/results/redo_${i}.txt")
    if [[ "${old}" != "${new}" ]]; then echo "task ${i}: VALUE MISMATCH, ${old} before, ${new} now"; exit 1; fi
    [[ -s "${OUT_DIR}/results/strategy_${i}.bin" ]] || { echo "task ${i}: no strategy written"; exit 1; }
    echo "[$(date '+%F %T')] task ${i}: same value ${new}, strategy written"
    exit 0
fi
run bash -c "${BUILD_DIR}/sixsix_solve --task ${i} --tt ${TT_BITS} --out /work/results/task_${i}.tmp && mv /work/results/task_${i}.tmp /work/results/task_${i}.txt"
cat "${OUT_DIR}/results/task_${i}.txt"
run bash -c "${BUILD_DIR}/sixsix_solve --combine /work/results/task_*.txt > /work/combined.tmp && mv /work/combined.tmp /work/combined.txt"   # the values so far
echo "[$(date '+%F %T')] task ${i}: done"
