#!/bin/bash
# LoRA SFT of another base model (for example Gemma 4) on ICE. Output goes to runs/<NAME>/sft-<domain>:
# `adapter` (small LoRA weights) and `final` (adapter merged into the base model, loads like any model).
# Submit from the code folder:
#   sbatch sft_lora.sbatch gemma-e2b math google/gemma-4-E2B
#   sbatch sft_lora.sbatch gemma-e2b code google/gemma-4-E2B
#   sbatch --time=4:00:00 sft_lora.sbatch gemma-e4b math google/gemma-4-E4B --epochs 2
# Extra flags go to train_sft.py. Re-submitting after a timeout resumes from the last saved epoch.
#SBATCH --job-name=sftlora
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00

set -eo pipefail
NAME="${1:?usage: sbatch sft_lora.sbatch NAME math|code MODEL [train_sft.py flags]}"
DOMAIN="${2:?usage: sbatch sft_lora.sbatch NAME math|code MODEL [train_sft.py flags]}"
MODEL="${3:?usage: sbatch sft_lora.sbatch NAME math|code MODEL [train_sft.py flags]}"
shift 3

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

LENGTH=1024
if [ "$DOMAIN" = code ]; then
  LENGTH=2048
fi
python train_sft.py --domain "$DOMAIN" --model "$MODEL" --max_length "$LENGTH" \
  --lora_r 64 --lr 1e-4 --epochs 2 --output_dir "runs/$NAME/sft-$DOMAIN" "$@"
echo "finished=$(date -Is)"
