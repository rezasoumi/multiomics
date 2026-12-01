#!/bin/bash
# Submit one Triton GPU job per method family (recommended for 61×30 runs).
# Run on Triton from the repo root after syncing code + filtered data.
#
#   bash submit_multiseed_30_kirc_filt_families.sh
#
# After all jobs finish, re-aggregate:
#   RUNS=all AGGREGATE_ONLY=1 sbatch run_multiseed_30_kirc_filt.slurm

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT}"
mkdir -p logs

FAMILIES=(
  mocss
  method1
  method1_vicreg
  method2
  method3
  method2_omidient
  omidient
  omidient_ortho
)

for f in "${FAMILIES[@]}"; do
  echo "Submitting RUNS=${f}"
  RUNS="${f}" sbatch --job-name="ms30kf_${f}" run_multiseed_30_kirc_filt.slurm
done

echo "Submitted ${#FAMILIES[@]} jobs. Watch: squeue -u \$USER"
echo "When done: RUNS=all AGGREGATE_ONLY=1 sbatch run_multiseed_30_kirc_filt.slurm"
