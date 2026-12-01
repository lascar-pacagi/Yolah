#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# opening_filter.sh — the user's opening filters for the weak solution (doc/solving.html):
# does the dev player, restricted for its first K moves to the moves passing a filter,
# keep its result against itself unrestricted? One array task per (filter, K);
# test/opening_filter_main.cpp. Filter "-": none (the control, expected 50 %). The letters:
# test/opening_filters.h (A G H: takes ≥ 1, 2, 3 moves from the opponent; B E C F: keeps
# away from our pieces or their lines; D: two enemy lines; W: next to a hole; N M: the better
# half by the net score; "+": the best excluded move as an exception). REPLIES=1: the slice
# of a proof (Black's fixed first move, then every White reply once; the filtered player is Black).
#
#     bash nnue/opening_filter.sh            # on the login node: submits the array
#     bash nnue/opening_filter.sh status     # per filter and K: score, Elo (95 %), share of the moves kept
#
# Results: OUT_DIR/filter_<F>_k<K>.csv, one line per game.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=openfilter
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
SCRIPT="${YOLAH_DIR}/nnue/opening_filter.sh"
OUT_DIR="${OUT_DIR:-${HOME}/OpeningFilter}"

FILTERS="${FILTERS:-- A G H B C E F W AC AF GF N M A+ G+ N+ GF+}"
REPLIES="${REPLIES:-0}"
KS="${KS:-4 6 8}"
GAMES="${GAMES:-500}"          # openings: each played twice (both colours)
MS="${MS:-50}"
CPUS="${CPUS:-16}"
MEM="${MEM:-16G}"
TIME="${TIME:-2-00:00:00}"
EXCLUDE="${EXCLUDE:-crn04,crn05,crn06,crn07,crn13,crn14,crn15}"   # broken for containers / no AVX2
STAGE="${STAGE:-${1:-submit}}"
read -r -a F_ARR <<< "${FILTERS}"
read -r -a K_ARR <<< "${KS}"
mkdir -p "${OUT_DIR}/logs"

if [[ "${STAGE}" == "submit" ]]; then
    n=$(( ${#F_ARR[@]} * ${#K_ARR[@]} ))
    sbatch -p insa-cpu --exclude="${EXCLUDE}" --array="0-$((n - 1))" \
        --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" \
        --export=ALL,STAGE=run,OUT_DIR="${OUT_DIR}",FILTERS="${FILTERS}",KS="${KS}",GAMES="${GAMES}",MS="${MS}",REPLIES="${REPLIES}" \
        --job-name=openfilter --output="${OUT_DIR}/logs/run_%A_%a.out" "${SCRIPT}"
    exit 0
fi

if [[ "${STAGE}" == "status" ]]; then
    python3 - "${OUT_DIR}" <<'EOF'
import csv, glob, math, os, sys
rows = {}
for p in glob.glob(os.path.join(sys.argv[1], "filter_*.csv")):
    for r in csv.reader(open(p)):
        if len(r) == 11:
            rows.setdefault((r[0], int(r[1]), r[9]), []).append(r)
def elo(s): return 400 * math.log10(s / (1 - s)) if 0 < s < 1 else float("nan")
print(f"{'mode':>7} {'filter':>6} {'K':>3} {'games':>6} {'W/D/L':>13} {'score':>6} {'Elo':>6} {'95 %':>16} {'kept':>6} {'opp moves':>9} {'split':>6} {'except.':>7}   as Black W/D/L")
for (f, k, rp) in sorted(rows, key=lambda x: (x[2], x[1], len(x[0]), x[0])):
    r = rows[(f, k, rp)]
    res = [int(x[5]) for x in r]
    w, d, l = res.count(1), res.count(0), res.count(-1)
    n = len(res); s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
    se = math.sqrt(var / n)
    kept = sum(float(x[6]) for x in r) / n
    rb = [int(x[5]) for x in r if x[4] == "black"]
    opp = math.exp(sum(float(x[7]) for x in r) / n)            # the opponent's moves while the filter is on (geometric mean)
    sp = sorted(int(x[8]) for x in r)
    print(f"{'replies' if rp == '1' else 'games':>7} {f:>6} {k:>3} {n:>6} {f'{w}/{d}/{l}':>13} {s:>6.3f} {elo(s):>+6.1f} [{elo(s - 1.96 * se):>+6.1f}, {elo(s + 1.96 * se):>+6.1f}] "
          f"{100 * kept:>5.0f}% {opp:>9.1f} {sp[n // 2]:>6} {sum(int(x[10]) for x in r) / n:>7.2f}   {rb.count(1)}/{rb.count(0)}/{rb.count(-1)}")
EOF
    squeue -u "${USER}" -n openfilter -o "%.18i %.10T %.10M %R" 2>/dev/null || true
    exit 0
fi

# ── STAGE=run (one array task): build for this CPU, play the games of one (filter, K) ──
export WORK_DIR="${OUT_DIR}"                     # /work in the container
source "${YOLAH_DIR}/nnue/alphazero_common.sh"   # SIF, run, build_alphazero_learn, CPU_TAG
i=${SLURM_ARRAY_TASK_ID:-0}
F=${F_ARR[$(( i / ${#K_ARR[@]} ))]}
K=${K_ARR[$(( i % ${#K_ARR[@]} ))]}
TAG=$( [[ "${F}" == "-" ]] && echo none || echo "${F}" | tr '+' 'x' )
[[ "${REPLIES}" == "1" ]] && TAG="${TAG}_replies"
build_alphazero_learn opening_filter
echo "[$(date '+%F %T')] filter ${F}, K ${K}: ${GAMES} openings × 2, ${MS} ms, node $(hostname)"
run bash -c "cd /Yolah/config && ${BUILD_DIR}/opening_filter search_study/dev_u29.cfg --filter '${F}' --k ${K} --games ${GAMES} --ms ${MS} \
    --threads ${SLURM_CPUS_PER_TASK:-${CPUS}} --seed 1 --replies ${REPLIES} --out /work/filter_${TAG}_k${K}.csv"
echo "[$(date '+%F %T')] filter ${F}, K ${K}: done"
