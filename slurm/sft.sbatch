#!/bin/bash
# SFT baseline (B1) on ICE, then a quick math accuracy check. The first job for each domain
# also builds its data split from data/raw. Submit from the code folder:
#   mkdir -p logs
#   sbatch sft.sbatch math
#   sbatch sft.sbatch code
#   sbatch sft.sbatch math --epochs 2          # extra flags go to train_sft.py
# Re-submitting the same command after a timeout resumes from the last saved epoch.
#SBATCH --job-name=sft
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH --exclude=atl1-1-03-004-21-0
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00

set -eo pipefail
DOMAIN="${1:?usage: sbatch sft.sbatch math|code [train_sft.py flags]}"
shift

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
# Everything was downloaded by setup_ice.sh on the login node
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Print progress to the log as it happens instead of at the end
export PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if [ ! -f "data/processed/$DOMAIN/test.jsonl" ]; then
  python prepare_data.py --domains "$DOMAIN"
fi

LENGTH=1024
if [ "$DOMAIN" = code ]; then
  LENGTH=2048
fi
python train_sft.py --domain "$DOMAIN" --max_length "$LENGTH" "$@"

# Code is scored by running tests, which is the shared eval's job
if [ "$DOMAIN" = math ]; then
  python quick_eval.py --model runs/sft-math/final --n 200 --out runs/sft-math/quick_eval
fi
echo "finished=$(date -Is)"
