#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

mkdir -p "${DATA_DIR}"

CT_URL="https://raw.githubusercontent.com/neurolabusc/niivue-images/main/CT_Abdo.nii.gz"
MR_URL="https://raw.githubusercontent.com/neurolabusc/niivue-images/main/MR_Gd.nii.gz"

echo "Downloading CT_Abdo.nii.gz..."
curl -fsSL "${CT_URL}" -o "${DATA_DIR}/CT_Abdo.nii.gz"

echo "Downloading MR_Gd.nii.gz..."
curl -fsSL "${MR_URL}" -o "${DATA_DIR}/MR_Gd.nii.gz"

ls -lh "${DATA_DIR}"
