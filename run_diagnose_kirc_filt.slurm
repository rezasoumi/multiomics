#!/bin/bash
# Filtered KIRC (disease=kirc_filt): diagnose what NMI / kNN / Ridge numbers measure.
# No training. Needs existing checkpoints under results/models_kirc_filt_*.
#SBATCH --job-name=kircf_diag
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu-a100-80g
#SBATCH --gpus=a100:1
#SBATCH --constraint=a100
#SBATCH --output=logs/diagnose_kirc_filt_%j.out
#SBATCH --error=logs/diagnose_kirc_filt_%j.err

set -euo pipefail

module purge
module load scicomp-pytorch-env

SCRATCH=/scratch/work/soumir1
REPO=${SCRATCH}/githubmultiomics/multiomics
export PYTHONPATH=${SCRATCH}/githubmultiomics:${SCRATCH}
export PYTHONNOUSERSITE=1

source ${SCRATCH}/multiomics/venv/bin/activate

cd ${REPO}
bash ${REPO}/setup_kirc_filt_data.sh
mkdir -p ${REPO}/logs ${REPO}/results

# loading_data.py expects cwd under code/<pkg>/ (../../data -> repo/data).
cd ${REPO}/code/method1_predictability

echo "=== KIRC filtered diagnostics (test split + all 289 samples) ==="
python -u -m multiomics.code.diagnose_kirc_labels \
  --modes test,all \
  --out ${REPO}/results/kirc_filt_diagnostics.json

echo "=== Done ==="
echo "Summary JSON: ${REPO}/results/kirc_filt_diagnostics.json"
