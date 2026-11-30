#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# solve_growth.sh — the exact solver's cost by number of free squares (doc/solving.qmd,
# "How to find out"): the factor per free square decides whether Yolah can be weakly
# solved. One array task per number of free squares; each solves positions of the 2025
# games (data/games) with test/solve_growth_main.cpp, one position per CPU, win/draw/loss,
# the application's solver options.
#
#     bash nnue/solve_growth.sh            # on the login node: submits the array
#     bash nnue/solve_growth.sh status     # per number of free squares: solved, timeouts,
#                                          # median nodes and time, factor per free square
#
# Results: OUT_DIR/free_<F>.txt, one line per position "free index solved value nodes ms"
# (solved 0: the timeout; its nodes are a lower bound). A task started again skips the
# positions already done.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=solvegrowth
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
SCRIPT="${YOLAH_DIR}/nnue/solve_growth.sh"
OUT_DIR="${OUT_DIR:-${HOME}/SolveGrowth}"

# ── settings (environment) ──────────────────────────────────────────────────
FREES="${FREES:-22 24 26 28 30 32 34 36}"
COUNTS="${COUNTS:-256 256 128 128 64 64 32 16}"   # positions per number of free squares
TIMEOUT_S="${TIMEOUT_S:-21600}"                   # per position (6 h)
CPUS="${CPUS:-16}"
MEM="${MEM:-16G}"
TIME="${TIME:-3-00:00:00}"
EXCLUDE="${EXCLUDE:-crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2
STAGE="${STAGE:-${1:-submit}}"

read -r -a FREE_ARR <<< "${FREES}"
read -r -a COUNT_ARR <<< "${COUNTS}"
mkdir -p "${OUT_DIR}/logs"

if [[ "${STAGE}" == "submit" ]]; then
    n=${#FREE_ARR[@]}
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="0-$((n - 1))" \
        --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" \
        --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",FREES="${FREES}",COUNTS="${COUNTS}",TIMEOUT_S="${TIMEOUT_S}" \
        --job-name=solvegrowth --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
    exit 0
fi

if [[ "${STAGE}" == "status" ]]; then
    python3 - "${OUT_DIR}" <<'EOF'
import glob, math, os, statistics, sys
rows = {}
for p in glob.glob(os.path.join(sys.argv[1], "free_*.txt")):
    for line in open(p):
        f = line.split()
        if len(f) == 6:
            rows.setdefault(int(f[0]), []).append((int(f[2]), int(f[3]), int(f[4]), float(f[5])))
print(f"{'free':>4} {'done':>5} {'timeouts':>8} {'median nodes':>14} {'median s':>9} {'max s':>8}  W/D/L for the side to move")
prev = None
for F in sorted(rows):
    r = rows[F]
    ok = [x for x in r if x[0] == 1]
    # timeouts count with their nodes so far (a lower bound): the median stays a lower bound
    nodes = sorted(x[2] for x in r)
    med = statistics.median(nodes) if nodes else 0
    meds = statistics.median(sorted(x[3] for x in r)) / 1000 if r else 0
    mx = max((x[3] for x in r), default=0) / 1000
    wdl = (sum(1 for x in ok if x[1] > 0), sum(1 for x in ok if x[1] == 0), sum(1 for x in ok if x[1] < 0))
    fac = ""
    if prev and prev[1] > 0 and med > 0:
        fac = f"  factor per free square {math.pow(med / prev[1], 1 / (F - prev[0])):.2f}"
    print(f"{F:>4} {len(r):>5} {len(r) - len(ok):>8} {med:>14,.0f} {meds:>9.1f} {mx:>8.0f}  {wdl[0]}/{wdl[1]}/{wdl[2]}{fac}")
    prev = (F, med)
EOF
    squeue -u "${USER}" -n solvegrowth -o "%.18i %.10T %.10M %R" 2>/dev/null || true
    exit 0
fi

# ── STAGE=run (one array task): build for this CPU, solve this number of free squares ──
export WORK_DIR="${OUT_DIR}"                     # /work in the container
source "${YOLAH_DIR}/nnue/alphazero_common.sh"   # SIF, run (container), CPU_TAG
i=${SLURM_ARRAY_TASK_ID:-0}
F=${FREE_ARR[$i]}
N=${COUNT_ARR[$i]}
BIN="/work/build/${CPU_TAG}/solve_growth"
echo "[$(date '+%F %T')] free ${F}: ${N} positions, ${SLURM_CPUS_PER_TASK:-${CPUS}} CPUs, timeout ${TIMEOUT_S} s, node $(hostname)"
run bash -c "set -e
    mkdir -p /work/build/${CPU_TAG}
    exec 9> /work/build/.lock_${CPU_TAG}
    flock 9
    cd /Yolah
    g++ -std=c++20 -O2 -march=native -Igame -Iplayer -Imisc test/solve_growth_main.cpp player/endgame_solver.cpp \
        player/solo_region.cpp game/game.cpp game/magic.cpp game/move.cpp game/zobrist.cpp -pthread -o ${BIN}"
run "${BIN}" /Yolah/data/games "${F}" "${N}" "/work/free_${F}.txt" --threads "${SLURM_CPUS_PER_TASK:-${CPUS}}" --timeout-s "${TIMEOUT_S}"
echo "[$(date '+%F %T')] free ${F}: done"
