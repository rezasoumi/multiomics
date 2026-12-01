#!/bin/bash
# Pull filtered-KIRC 30-seed aggregates from Triton → results/multiseed_30_kirc_filt/
#
# Usage (from laptop repo root):
#   bash fetch_multiseed_30_kirc_filt.sh
#   HOST=triton_via_kosh bash fetch_multiseed_30_kirc_filt.sh
#
# Optional: also pull per-seed metrics JSON (small) for local re-aggregate:
#   WITH_METRICS=1 bash fetch_multiseed_30_kirc_filt.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
HOST="${HOST:-triton_via_kosh}"
REMOTE_REPO="${REMOTE_REPO:-/scratch/work/soumir1/githubmultiomics/multiomics}"
REMOTE_SUMMARY="${REMOTE_REPO}/results/multiseed_30_kirc_filt"
LOCAL_SUMMARY="${ROOT}/results/multiseed_30_kirc_filt"

mkdir -p "${LOCAL_SUMMARY}"

echo "=== Fetch aggregates: ${HOST}:${REMOTE_SUMMARY}/ → ${LOCAL_SUMMARY}/ ==="
rsync -avz --progress \
  "${HOST}:${REMOTE_SUMMARY}/" \
  "${LOCAL_SUMMARY}/"

if [[ "${WITH_METRICS:-0}" == "1" ]]; then
  echo "=== Fetch per-seed metrics_multiseed.json under models_kirc_filt_* ==="
  rsync -avz --progress \
    --include='models_kirc_filt_*/' \
    --include='models_kirc_filt_*/**/' \
    --include='metrics_multiseed.json' \
    --exclude='*' \
    "${HOST}:${REMOTE_REPO}/results/" \
    "${ROOT}/results/" \
    --prune-empty-dirs
fi

echo "=== Done ==="
ls -la "${LOCAL_SUMMARY}"
