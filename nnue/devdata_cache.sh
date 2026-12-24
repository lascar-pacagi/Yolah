#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# devdata_cache.sh — the training cache of the new games (gen_dev_data.sh, their
# 4 symmetries) and of the older ~988 M positions, shuffled together
# (devdata_cache.py). Can be submitted while the games are still being played:
# it takes those finished at its start.
#
#     sbatch nnue/devdata_cache.sh                  # from ~/Yolah → ~/DevData/cache_all
#     OLD_CACHE= OUT_DIR=$HOME/DevData/cache_new sbatch nnue/devdata_cache.sh      # the new games alone
#     STAGE=check sbatch nnue/devdata_cache.sh      # reads random windows again
#
# Size: 196 bytes a position (~295 GB for 1.5 billion); it stops at once if the
# disk has not enough room. A cache without meta.json is not finished: submit again.
# Then the trainings: CACHE_DIR=$HOME/DevData/cache_all, see transformer_value_policy.sh.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=devcache
#SBATCH -p insa-cpu
#SBATCH --exclude=crn01,crn02,crn03,crn04,crn05,crn06,crn07,crn13,crn14,crn15
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=devcache_%j.out
set -euo pipefail
YOLAH_DIR="${YOLAH_DIR:-${HOME}/Yolah}"
DATA_DIR="${DATA_DIR:-${HOME}/DevData}"
OUT_DIR="${OUT_DIR:-${DATA_DIR}/cache_all}"
OLD_CACHE="${OLD_CACHE-${HOME}/NNUE/DistillationNNUE/cache}"      # set but empty: no older cache
source "${YOLAH_DIR}/nnue/alphazero_common.sh"                    # SIF, WSL_BIND
mkdir -p "${OUT_DIR}"
BINDS=(--bind "${YOLAH_DIR}:/Yolah" --bind "${DATA_DIR}/games:/games:ro" --bind "${OUT_DIR}:/out")
ARGS=(/games /out --procs "${SLURM_CPUS_PER_TASK:-2}")
if [[ -n "${OLD_CACHE}" ]]; then
    [[ -f "${OLD_CACHE}/policies.i16" ]] || { echo "no ${OLD_CACHE}/policies.i16 (OLD_CACHE=...)" >&2; exit 1; }
    BINDS+=(--bind "${OLD_CACHE}:/old:ro")
    ARGS+=(--old-cache /old)
fi
[[ "${STAGE:-build}" == check ]] && ARGS=(--check /out)
echo "[$(date '+%F %T')] $(hostname): ${OUT_DIR}, older cache: ${OLD_CACHE:-none}"
singularity exec "${WSL_BIND[@]}" "${BINDS[@]}" "${SIF}" bash -c "cd /Yolah/nnue && python3 devdata_cache.py ${ARGS[*]}"
echo "[$(date '+%F %T')] done"
