#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG_FILE="${CONFIG_FILE:-configs/train_mixture_test_all_lightest.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/mixture_test_all_lightest}"
NUM_GPUS="${NUM_GPUS:-1}"
FROM_PRETRAINED="${FROM_PRETRAINED:-}"

CMD=(
  python main.py
  --num-gpus "${NUM_GPUS}"
  --config-file "${CONFIG_FILE}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
)

if [[ -n "${FROM_PRETRAINED}" ]]; then
  CMD+=(--from-pretrained "${FROM_PRETRAINED}")
fi

# Pass through additional config overrides, e.g.:
#   bash scripts/train.sh SOLVER.IMS_PER_BATCH 16
if [[ $# -gt 0 ]]; then
  CMD+=("$@")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
