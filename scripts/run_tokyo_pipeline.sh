#!/usr/bin/env bash
set -Eeuo pipefail

# Reproducible compute-limited Tokyo experiment pipeline for one NVIDIA GPU.
#
# Usage:
#   bash scripts/run_tokyo_pipeline.sh /path/to/dataset_TSMC2014_TKY.txt
#
# Optional overrides:
#   PROJECT_ROOT=/path/to/ISCE-MSAHG
#   PYTHON_BIN=/root/miniconda3/envs/d2l/bin/python
#   DEVICE_ID=0 SEED=2023 BATCH_SIZE=200 EVAL_BATCH_SIZE=256
#
# The script has no wall-clock timeout. Completed stages are skipped by their
# immutable result marker, so an interrupted server session can be resumed.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE_ID="${DEVICE_ID:-0}"
SEED="${SEED:-2023}"
BATCH_SIZE="${BATCH_SIZE:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
RAW_FILE="${1:-${PROJECT_ROOT}/data/raw/TSMC2014/dataset_TSMC2014_TKY.txt}"

COMMON_ROOT="${PROJECT_ROOT}/code/common"
MSAHG_ROOT="${PROJECT_ROOT}/code/baselines/MSAHG"
DEEPMOVE_ROOT="${PROJECT_ROOT}/code/baselines/DeepMove"
DCHL_ROOT="${PROJECT_ROOT}/code/baselines/DCHL"
ISCE_ROOT="${PROJECT_ROOT}/code/ISCE-MSAHNG"
DATASET="TKY_TSMC2014_subset"
DATA_DIR="${PROJECT_ROOT}/data/processed/${DATASET}"
OUTPUT_ROOT="${PROJECT_ROOT}/outputs/${DATASET}/seed${SEED}"
LOG_ROOT="${OUTPUT_ROOT}/pipeline_logs"

MSAHG_DIR="${OUTPUT_ROOT}/MSAHG"
DEEPMOVE_DIR="${OUTPUT_ROOT}/DeepMove"
DCHL_DIR="${OUTPUT_ROOT}/DCHL"
STATE_PRETRAIN_DIR="${OUTPUT_ROOT}/state_pretrain"
ISCE_DIR="${OUTPUT_ROOT}/ISCE_v2"
ISCE_NO_SCENES_DIR="${OUTPUT_ROOT}/ISCE_v2_no_scenes"
ISCE_STATE_ONLY_DIR="${OUTPUT_ROOT}/ISCE_v2_state_only"

mkdir -p "${LOG_ROOT}"

if [[ ! -f "${RAW_FILE}" ]]; then
  echo "Tokyo raw data not found: ${RAW_FILE}" >&2
  exit 2
fi

run_stage() {
  local name="$1"
  local marker="$2"
  shift 2
  if [[ -f "${marker}" ]]; then
    echo "[skip] ${name}: ${marker} already exists"
    return 0
  fi
  echo "[start] ${name} $(date --iso-8601=seconds)"
  "$@" 2>&1 | tee "${LOG_ROOT}/${name}.log"
  if [[ ! -f "${marker}" ]]; then
    echo "[error] ${name} finished without marker: ${marker}" >&2
    exit 3
  fi
  echo "[done] ${name} $(date --iso-8601=seconds)"
}

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export TOKENIZERS_PARALLELISM=false

run_stage preprocess "${DATA_DIR}/split_manifest.json" \
  "${PYTHON_BIN}" "${COMMON_ROOT}/prepare_tsmc2014_city.py" \
  --raw-file "${RAW_FILE}" \
  --output-dir "${DATA_DIR}" \
  --dataset-name "${DATASET}" \
  --city-name Tokyo \
  --city-center-lat 35.681236 \
  --city-center-lon 139.767125 \
  --user-fraction 0.70 \
  --sampling-seed "${SEED}" \
  --min-train-poi-count 5 \
  --tourist-threshold 0.05 \
  --downtown-radius-km 10

run_stage audit "${DATA_DIR}/audit_report.json" \
  "${PYTHON_BIN}" "${COMMON_ROOT}/audit_tsmc2014_reconstruction.py" \
  --data-dir "${DATA_DIR}"

# A failed audit also writes a diagnostic JSON. Never treat that file as a
# successful marker on resume.
"${PYTHON_BIN}" -c \
  'import json,sys; report=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if report.get("passed") is True else "dataset audit did not pass")' \
  "${DATA_DIR}/audit_report.json"

# MSAHG architecture and APS use the source configuration defaults. The only
# protocol changes are train-only graphs, validation checkpoint selection and
# a single final test evaluation.
run_stage msahg "${MSAHG_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${MSAHG_ROOT}/run_clean.py" \
  --dataset "${DATASET}" \
  --data_dir "${DATA_DIR}" \
  --save_dir "${MSAHG_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 100 \
  --patience 10 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --divide_epoch 20 \
  --aps_mode on \
  --weight_decay

# DeepMove is evaluated independently from the ISCE state pretraining tower.
run_stage deepmove "${DEEPMOVE_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${DEEPMOVE_ROOT}/run.py" \
  --data_dir "${DATA_DIR}" \
  --save_dir "${DEEPMOVE_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 20 \
  --patience 20 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --selection_metric balanced

run_stage dchl "${DCHL_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${DCHL_ROOT}/run.py" \
  --data_dir "${DATA_DIR}" \
  --save_dir "${DCHL_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 30 \
  --patience 7 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}"

# Auxiliary pretraining for the ISCE individual-state tower.
run_stage state_pretrain "${STATE_PRETRAIN_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${ISCE_ROOT}/run_state_pretrain.py" \
  --data_dir "${DATA_DIR}" \
  --save_dir "${STATE_PRETRAIN_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 40 \
  --patience 7 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}"

run_stage isce_v2 "${ISCE_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${ISCE_ROOT}/run.py" \
  --data_dir "${DATA_DIR}" \
  --backbone_checkpoint "${MSAHG_DIR}/${DATASET}.pt" \
  --state_checkpoint "${STATE_PRETRAIN_DIR}/individual_state.pt" \
  --save_dir "${ISCE_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 40 \
  --patience 7 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --lr 0.0003 \
  --graph_weight 0.12 \
  --state_aux_weight 0.30 \
  --distill_weight 0.03 \
  --scene_lr_multiplier 5 \
  --selection_metric balanced

run_stage isce_v2_no_scenes "${ISCE_NO_SCENES_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${ISCE_ROOT}/run.py" \
  --data_dir "${DATA_DIR}" \
  --backbone_checkpoint "${MSAHG_DIR}/${DATASET}.pt" \
  --state_checkpoint "${STATE_PRETRAIN_DIR}/individual_state.pt" \
  --save_dir "${ISCE_NO_SCENES_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 40 \
  --patience 7 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --lr 0.0003 \
  --graph_weight 0.12 \
  --state_aux_weight 0.30 \
  --distill_weight 0.03 \
  --scene_lr_multiplier 5 \
  --selection_metric balanced \
  --disable_scenes

run_stage isce_v2_state_only "${ISCE_STATE_ONLY_DIR}/test_results.json" \
  "${PYTHON_BIN}" "${ISCE_ROOT}/run.py" \
  --data_dir "${DATA_DIR}" \
  --backbone_checkpoint "${MSAHG_DIR}/${DATASET}.pt" \
  --state_checkpoint "${STATE_PRETRAIN_DIR}/individual_state.pt" \
  --save_dir "${ISCE_STATE_ONLY_DIR}" \
  --seed "${SEED}" \
  --deviceID "${DEVICE_ID}" \
  --num_epochs 40 \
  --patience 7 \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --lr 0.0003 \
  --graph_weight 0.12 \
  --state_aux_weight 0.30 \
  --distill_weight 0.03 \
  --scene_lr_multiplier 5 \
  --selection_metric balanced \
  --disable_scenes \
  --disable_graph

"${PYTHON_BIN}" "${COMMON_ROOT}/summarize_tokyo.py" \
  --output-root "${OUTPUT_ROOT}" \
  --dataset "${DATASET}"

echo "[complete] all Tokyo experiments finished $(date --iso-8601=seconds)"
echo "Summary: ${OUTPUT_ROOT}/TOKYO_results.md"
