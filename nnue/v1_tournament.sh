#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# v1_tournament.sh — the tournament before version 1 of the application: do the
# new networks replace those of MCTS ResNet, Minimax NNUE dev and ResNet
# intuitif, and what are the Elo ratings of these three AIs?
#
#     bash ~/Yolah/nnue/v1_tournament.sh check         # the networks: ready or missing
#     bash ~/Yolah/nnue/v1_tournament.sh               # submit the jobs (login node)
#     bash ~/Yolah/nnue/v1_tournament.sh status        # ratings of all the games so far
#     ONLY=top_3 bash ~/Yolah/nnue/v1_tournament.sh    # (re)submit one job: it goes on where it stopped
#
# Two groups of players (config/v1_tournament/make_configs.py), 1 s per move,
# 4 threads, balanced openings played with both colours:
#     top         MCTS ResNet and dev, each with the application's network and the new ones
#     intuitive   ResNet intuitif (application, 256x30, 512x30) against the AIs of its
#                 strength; the two dev are in both groups, so that all the ratings are linked
# The other AIs of the application have not changed: they keep their Elo, and
# nnue193 (3020 in the application) is the anchor, so the ratings read on its scale.
#
# A GPU plays one game at a time, so the games are spread over several GPU jobs
# (TOP_JOBS, INTUITIVE_JOBS), each with its own directory and its own order of the
# openings. A round of top is 18 games on the GPU, about 18 minutes; of intuitive, 42
# games, about 20 minutes: 100 rounds are 30 to 35 h, and by default 800 games per pair
# in top, 400 in intuitive.
#
# The networks are copied once into BASE/nets: a training that goes on, or a
# new file under the same name, does not change a tournament under way. To play others, use
# a new BASE. The NNUE is the last epoch of the second step of the fine-tuning
# (header of nnue_persp_distill.sh); another file: NNUE_PT=...
# ────────────────────────────────────────────────────────────────────────────
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
BASE="${BASE:-${HOME}/TournamentV1}"
TOP_JOBS="${TOP_JOBS:-4}"
INTUITIVE_JOBS="${INTUITIVE_JOBS:-2}"
ROUNDS="${ROUNDS:-100}"
TIME_US="${TIME_US:-1000000}"
GPU_EXCLUDE="${GPU_EXCLUDE:-crn22,crn23}"                # crn22: no containers; crn23: excluded by tournament.sh
SIF="${SIF:-${HOME}/AlphaZeroLearn/alphazero_learn.sif}"
RUNS="${RUNS:-${HOME}/TransformerVP/all}"
RESNET_256="${RESNET_256:-${RUNS}/resnet_ft_c256_ln/transformer.ts}"
RESNET_512="${RESNET_512:-${RUNS}/resnet_ft_c512_ln/transformer.ts}"
APP_512="${APP_512:-${HOME}/TransformerVP/ladder/resnet_ft_c512/transformer.ts}"   # the application's models/resnet_ft_512.ts
NNUE_RUN="${NNUE_RUN:-${HOME}/DevData/models_t256/k8_them_g046_qat_l2048_ib4f_ref2u_z22_az20}"
NNUE_PT="${NNUE_PT:-$(ls "${NNUE_RUN}"/nnue_persp_*_distill.*.pt 2>/dev/null | sort -V | tail -1 || true)}"
NETS="${BASE}/nets"

# Ready or missing, one line per network; fails if one is missing.
check() {
    local ok=0 name src
    while read -r name src; do
        if [[ -s "${NETS}/${name}" ]]; then echo "  ready    ${name} (in ${NETS})"
        elif [[ -n "${src}" && -s "${src}" ]]; then echo "  ready    ${name} ← ${src} ($(date -r "${src}" '+%F %T'))"
        else echo "  MISSING  ${name} ← ${src:-${NNUE_RUN}/nnue_persp_*_distill.*.pt}"; ok=1; fi
    done <<EOF
resnet_256.ts ${RESNET_256}
resnet_512.ts ${RESNET_512}
intuitive_app.ts ${APP_512}
nnue_2048.quantized.txt ${NNUE_PT}
EOF
    return ${ok}
}

copy_net() {   # source, name: written under another name first, a copy cut short is never used
    [[ -s "${NETS}/$2" ]] && return
    cp "$1" "${NETS}/$2.part" && mv "${NETS}/$2.part" "${NETS}/$2"
    echo "$2 $1 $(date -r "$1" '+%F %T')" >> "${NETS}/sources.txt"
}

case "${1:-submit}" in
check)
    check || exit 1 ;;
status)
    files=()
    for f in "${BASE}"/{top,intuitive}_*/games.csv; do [[ -f "${f}" ]] && files+=("${f}"); done
    (( ${#files[@]} )) || { echo "no games yet in ${BASE}/*/games.csv"; exit 1; }
    for f in "${files[@]}"; do echo "  ${f}: $(( $(wc -l < "${f}") - 1 )) games"; done
    anchor=()
    if tail -qn +2 "${files[@]}" | cut -d, -f4,5 | grep -qw nnue193; then anchor=(--anchor nnue193 --anchor-elo 3020)
    else echo "(no game of nnue193 yet: the mean of the players is 0)"; fi
    python3 "${YOLAH_DIR}/test/tournament_elo.py" "${files[@]}" "${anchor[@]}" --matrix "${BASE}/pairs.csv" ;;
submit)
    check || { echo "nothing submitted" >&2; exit 1; }
    mkdir -p "${NETS}"
    copy_net "${RESNET_256}" resnet_256.ts
    copy_net "${RESNET_512}" resnet_512.ts
    copy_net "${APP_512}" intuitive_app.ts
    oid=$(git -C "${YOLAH_DIR}" show HEAD:models/resnet_ft_512.ts | sed -n 's/^oid sha256://p')
    [[ "$(sha256sum < "${NETS}/intuitive_app.ts" | cut -d' ' -f1)" == "${oid}" ]] \
        || { echo "${NETS}/intuitive_app.ts is not the application's models/resnet_ft_512.ts (APP_512=...)" >&2; exit 1; }
    if [[ ! -s "${NETS}/nnue_2048.quantized.txt" ]]; then
        copy_net "${NNUE_PT}" nnue_2048.pt
        mkdir -p "${NETS}/export"
        singularity exec --bind "${YOLAH_DIR}:/Yolah" --bind "${NETS}:/nets" "${SIF}" \
            bash -c "cd /Yolah/nnue && python3 export_value_nets.py --persp /nets/nnue_2048.pt /nets/export"
        mv "${NETS}/export/nnue_2048.quantized.txt" "${NETS}/"
    fi
    for job in $(seq -f 'top_%g' 1 "${TOP_JOBS}") $(seq -f 'intuitive_%g' 1 "${INTUITIVE_JOBS}"); do
        [[ -n "${ONLY:-}" && "${ONLY}" != "${job}" ]] && continue
        dir="${BASE}/${job}"
        mkdir -p "${dir}/nets"
        for f in resnet_256.ts resnet_512.ts intuitive_app.ts nnue_2048.quantized.txt; do
            [[ -s "${dir}/nets/${f}" ]] || ln "${NETS}/${f}" "${dir}/nets/${f}"     # the same file, no copy
        done
        jid=$(cd "${dir}" && sbatch --parsable --job-name="v1_${job}" --time=3-00:00:00 --exclude="${GPU_EXCLUDE}" \
            --output="${dir}/v1_%j.out" --error="${dir}/v1_%j.out" \
            --export=ALL,TOURNAMENT_DIR="${dir}",PLAYERS="/Yolah/config/v1_tournament/players_${job%_*}.txt",THREADS=4,TIME_US="${TIME_US}",BOOK=/Yolah/config/openings/balanced.txt,SEED="${job##*_}",ROUNDS="${ROUNDS}" \
            "${YOLAH_DIR}/nnue/tournament.sh")
        echo "${job}: ${jid} → ${dir}/games.csv"
    done
    echo "ratings: bash ${YOLAH_DIR}/nnue/v1_tournament.sh status" ;;
*)
    echo "usage: v1_tournament.sh [check|submit|status]" >&2; exit 2 ;;
esac
