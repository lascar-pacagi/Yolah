#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# split_study.sh — can Black force the board to split early? (doc/solving.html, the
# weak-solving project: the opening tree must narrow). One array task per margin of
# value Black may give up to shape the board; each plays GAMES games for each of three
# pairings (dev vs dev, shaper vs dev, shaper vs connector: test/split_study_main.cpp).
#
#     bash nnue/split_study.sh            # on the login node: submits the array
#     bash nnue/split_study.sh status     # per pairing and margin: the split, White's mobility, the results
#
# Results: OUT_DIR/split_<margin>.csv, one line per game (pairing, margin, ms, game,
# free squares at the split (0: never), White's mean number of moves before it, Black's
# value at the split, result for Black).
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=splitstudy
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
SCRIPT="${YOLAH_DIR}/nnue/split_study.sh"
OUT_DIR="${OUT_DIR:-${HOME}/SplitStudy}"

MARGINS="${MARGINS:-0.05 0.15 0.3}"
GAMES="${GAMES:-200}"
MS="${MS:-100}"
CPUS="${CPUS:-16}"
MEM="${MEM:-16G}"
TIME="${TIME:-3-00:00:00}"
EXCLUDE="${EXCLUDE:-crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2
STAGE="${STAGE:-${1:-submit}}"
read -r -a MARGIN_ARR <<< "${MARGINS}"
mkdir -p "${OUT_DIR}/logs"

if [[ "${STAGE}" == "submit" ]]; then
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="0-$((${#MARGIN_ARR[@]} - 1))" \
        --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" \
        --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",MARGINS="${MARGINS}",GAMES="${GAMES}",MS="${MS}" \
        --job-name=splitstudy --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
    exit 0
fi

if [[ "${STAGE}" == "status" ]]; then
    python3 - "${OUT_DIR}" <<'EOF'
import csv, glob, os, statistics, sys
rows = {}
for p in glob.glob(os.path.join(sys.argv[1], "split_*.csv")):
    for r in csv.reader(open(p)):
        if len(r) == 8:
            rows.setdefault((r[0], float(r[1])), []).append(r)
print(f"{'pairing':<22} {'margin':>6} {'games':>5} {'split median':>12} {'never':>5} {'split >= 36 free':>16} {'White moves':>11} {'value':>6}  Black W/D/L")
for (pair, m) in sorted(rows, key=lambda k: (k[1], k[0])):
    r = rows[(pair, m)]
    sp = [int(x[4]) for x in r]
    early = sum(1 for s in sp if s >= 36)
    w = sum(1 for x in r if int(x[7]) > 0); d = sum(1 for x in r if int(x[7]) == 0); l = len(r) - w - d
    print(f"{pair:<22} {m:>6.2f} {len(r):>5} {statistics.median(sp):>12} {sp.count(0):>5} {early:>16} "
          f"{statistics.mean(float(x[5]) for x in r):>11.1f} {statistics.mean(float(x[6]) for x in r):>+6.2f}  {w}/{d}/{l}")
EOF
    squeue -u "${USER}" -n splitstudy -o "%.18i %.10T %.10M %R" 2>/dev/null || true
    exit 0
fi

# ── STAGE=run (one array task): build split_study for this CPU, play the games ──
export WORK_DIR="${OUT_DIR}"                     # /work in the container
source "${YOLAH_DIR}/nnue/alphazero_common.sh"   # SIF, run, build_alphazero_learn, CPU_TAG
i=${SLURM_ARRAY_TASK_ID:-0}
M=${MARGIN_ARR[$i]}
build_alphazero_learn split_study
echo "[$(date '+%F %T')] margin ${M}: ${GAMES} games per pairing, ${MS} ms per search, ${SLURM_CPUS_PER_TASK:-${CPUS}} threads, node $(hostname)"
run bash -c "cd /Yolah/config && ${BUILD_DIR}/split_study search_study/dev_u29.cfg --games ${GAMES} --ms ${MS} --margin ${M} \
    --threads ${SLURM_CPUS_PER_TASK:-${CPUS}} --seed 1 --out /work/split_${M}.csv"
echo "[$(date '+%F %T')] margin ${M}: done"
