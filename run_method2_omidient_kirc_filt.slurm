#!/bin/bash
# Filtered KIRC (disease=kirc_filt): top-1000 gene/meth variance; miRNA top-503.
# Data: data/KIRC/data_filtered/ (in git). Raw kirc stays under models_kirc_*.
#SBATCH --job-name=m2omi_kircf
#SBATCH --time=96:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# torch 2.12+cu130 has no V100 (sm_70) kernels — require A100+
#SBATCH --partition=gpu-a100-80g
#SBATCH --gpus=a100:1
#SBATCH --constraint=a100
#SBATCH --output=logs/method2_omidient_kirc_filt_%j.out
#SBATCH --error=logs/method2_omidient_kirc_filt_%j.err

set -euo pipefail

module purge
module load scicomp-pytorch-env

SCRATCH=/scratch/work/soumir1
REPO=${SCRATCH}/githubmultiomics/multiomics
export PYTHONPATH=${SCRATCH}/githubmultiomics:${SCRATCH}

source ${SCRATCH}/multiomics/venv/bin/activate

cd ${REPO}/code/method2_omidient_private
mkdir -p ${REPO}/results ${REPO}/logs

# Unpack data.zip into data/KIRC/ if omics CSVs are missing (see setup_kirc_filt_data.sh)
bash ${REPO}/setup_kirc_filt_data.sh

echo "=== Host: $(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ==="
python -u -c "import torch; import multiomics.code.method2_omidient_private.model as m; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'model_ok', m.__file__)"

echo "=== Method 2 + OMIDIENT private (KIRC): joint train ==="
echo "=== Shared: Method-2 AE + contrastive; Private: product-Dirichlet (K=4) ==="
echo "=== Grid: coarse 3x3x3=27; Fixed: lr/wd=MOCSS-kirc (lr=2e-4) ==="
echo "=== Results: results/models_kirc_filt_method2_omidient/ ==="

python -u hyperparam_tuning.py \
  --disease kirc_filt \
  --epochs 100 \
  --batch-size 32 \
  --k-groups 4 \
  --grid-search coarse \
  --resume \
  --rank-metric eval_loss

echo "=== Final summarize (best by fixed eval_loss) ==="
python -u hyperparam_tuning.py --disease kirc_filt --summarize-only --rank-metric eval_loss

echo "=== Best config ==="
python -u -c "
import json
print(open('../../results/models_kirc_filt_method2_omidient/best_config.json').read())
"

BEST=$(python -u -c "import json; print(json.load(open('../../results/models_kirc_filt_method2_omidient/best_config.json'))['config'])")
echo "=== Re-evaluate best with plots: ${BEST} ==="
python -u evaluate.py --disease kirc_filt --config "${BEST}"

echo "=== Done ==="
echo "Leaderboard: ${REPO}/results/models_kirc_filt_method2_omidient/leaderboard.csv"
echo "Best JSON: ${REPO}/results/models_kirc_filt_method2_omidient/best_config.json"
