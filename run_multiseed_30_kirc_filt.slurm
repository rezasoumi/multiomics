#!/bin/bash
#SBATCH --job-name=ms30_kircf
#SBATCH --time=96:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
# torch 2.12+cu130 has no V100 (sm_70) kernels — require A100+
#SBATCH --partition=gpu-a100-80g
#SBATCH --gpus=a100:1
#SBATCH --constraint=a100
#SBATCH --output=logs/multiseed30_kirc_filt_%j.out
#SBATCH --error=logs/multiseed30_kirc_filt_%j.err

# Filtered KIRC (BRCA-matched HV features): top-10 per method (top-5 for OMIDIENT
# variants) × seeds 21..50. Same layout as BRCA multiseed_30.
#
# Submit (from Triton repo root):
#   sbatch run_multiseed_30_kirc_filt.slurm
#
# Prefer one family per GPU job (61 configs × 30 seeds is heavy for one 96h slot):
#   for f in mocss method1 method1_vicreg method2 method3 method2_omidient omidient omidient_ortho; do
#     RUNS=$f sbatch --job-name=ms30kf_$f run_multiseed_30_kirc_filt.slurm
#   done
# Then re-aggregate once everything finished:
#   RUNS=all AGGREGATE_ONLY=1 sbatch run_multiseed_30_kirc_filt.slurm
#
# Env overrides: SEEDS RUNS EPOCHS BATCH SUMMARY_DIR AGGREGATE_ONLY

set -euo pipefail

module purge
module load scicomp-pytorch-env

SCRATCH=/scratch/work/soumir1
REPO=${SCRATCH}/githubmultiomics/multiomics
export PYTHONPATH=${SCRATCH}/githubmultiomics:${SCRATCH}
export PYTHONNOUSERSITE=1

source ${SCRATCH}/multiomics/venv/bin/activate

mkdir -p ${REPO}/results ${REPO}/logs ${REPO}/results/multiseed_30_kirc_filt
mkdir -p \
  ${REPO}/results/models_kirc_filt_ae \
  ${REPO}/results/models_kirc_filt_method1 \
  ${REPO}/results/models_kirc_filt_method1_vicreg \
  ${REPO}/results/models_kirc_filt_method2 \
  ${REPO}/results/models_kirc_filt_method2_omidient \
  ${REPO}/results/models_kirc_filt_ProdGammaDirVae \
  ${REPO}/results/models_kirc_filt_method3
cd ${REPO}/code/multiseed

# Per-seed: results/models_kirc_filt_*/<config>/seed_<N>/
# Aggregate: results/multiseed_30_kirc_filt/
SEEDS=${SEEDS:-21-50}
RUNS=${RUNS:-all}
EPOCHS=${EPOCHS:-100}
BATCH=${BATCH:-32}
SUMMARY_DIR=${SUMMARY_DIR:-${REPO}/results/multiseed_30_kirc_filt}
AGGREGATE_ONLY=${AGGREGATE_ONLY:-0}

echo "=== Host: $(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ==="
python -u -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -u -m multiomics.code.multiseed.run --registry kirc_filt --list-runs

EXTRA=()
if [[ "${AGGREGATE_ONLY}" == "1" ]]; then
  EXTRA+=(--aggregate-only)
  echo "=== Aggregate-only (no train) ==="
else
  EXTRA+=(--resume)
fi

echo "=== Multi-seed kirc_filt: runs=${RUNS} seeds=${SEEDS} epochs=${EPOCHS} ==="
echo "=== Summary dir: ${SUMMARY_DIR} ==="

python -u -m multiomics.code.multiseed.run \
  --registry kirc_filt \
  --runs "${RUNS}" \
  --seeds "${SEEDS}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH}" \
  --summary-dir "${SUMMARY_DIR}" \
  "${EXTRA[@]}"

echo "=== Done ==="
echo "Fetch to laptop (from repo root):"
echo "  bash fetch_multiseed_30_kirc_filt.sh"
echo "Or:"
echo "  rsync -avz triton_via_kosh:${SUMMARY_DIR}/ results/multiseed_30_kirc_filt/"
echo "Server files:"
echo "  ${SUMMARY_DIR}/summary.json"
echo "  ${SUMMARY_DIR}/readme_snippets.md"
echo "  ${SUMMARY_DIR}/summary_flat.csv"
