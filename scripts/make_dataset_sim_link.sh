#!/usr/bin/env bash
# Create dataset symlinks expected by BridgeDepth under <PROJECT_ROOT>/datasets.
#
# Usage:
#   bash scripts/make_dataset_sim_link.sh [PROJECT_ROOT] [DATASET_ROOT]
#
# Examples:
#   bash scripts/make_dataset_sim_link.sh /app /data/datasets
#   DATASET_ROOT=/data/datasets bash scripts/make_dataset_sim_link.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="${1:-${DEFAULT_PROJECT_ROOT}}"
DATASET_ROOT="${2:-${DATASET_ROOT:-}}"

if [[ -z "${DATASET_ROOT}" ]]; then
  echo "ERROR: DATASET_ROOT is required."
  echo "Usage: bash scripts/make_dataset_sim_link.sh [PROJECT_ROOT] [DATASET_ROOT]"
  echo "Or set DATASET_ROOT as an environment variable."
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/datasets"

link_dataset() {
  local dst_rel="$1"
  shift

  local src_path=""
  local candidate=""
  for candidate in "$@"; do
    if [[ -d "${DATASET_ROOT}/${candidate}" ]]; then
      src_path="${DATASET_ROOT}/${candidate}"
      break
    fi
  done

  if [[ -z "${src_path}" ]]; then
    echo "[SKIP] Source not found for datasets/${dst_rel} (checked: $*)"
    return 0
  fi

  local dst_path="${PROJECT_ROOT}/datasets/${dst_rel}"
  mkdir -p "$(dirname "${dst_path}")"

  if [[ -L "${dst_path}" ]]; then
    rm -f "${dst_path}"
  elif [[ -e "${dst_path}" ]]; then
    echo "[SKIP] Destination exists and is not a symlink: ${dst_path}"
    return 0
  fi

  ln -s "${src_path}" "${dst_path}"
  echo "[OK] ${dst_path} -> ${src_path}"
}

link_dataset "FSD" "FSD"
link_dataset "KITTI/KITTI_2012" "KITTI12" "KITTI_2012"
link_dataset "KITTI/KITTI_2015" "KITTI15" "KITTI_2015"
link_dataset "Middlebury" "Middlebury"
link_dataset "SintelStereo" "SintelStereo" "Sintel"
link_dataset "CREStereo" "CREStereo"
link_dataset "FallingThings" "FallingThings"
link_dataset "InStereo2K" "InStereo2K"
link_dataset "VKITTI2" "VKITTI2" "VirtualKitti2" "VirtualKITTI2"
link_dataset "ETH3D" "ETH3D"
link_dataset "SceneFlow" "SceneFlow"
