#!/bin/bash
# Quick math accuracy for any model on the 200-problem test sample. Submit from the code folder:
#   sbatch quick_eval.sbatch HuggingFaceTB/SmolLM2-1.7B runs/b0-math --fewshot 3   # B0, base model
#   sbatch quick_eval.sbatch runs/sft-math/final runs/sft-math                     # B1, SFT
# Results land in <out>/quick_eval/summary.json.
#SBATCH --job-name=qeval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00

set -eo pipefail
MODEL="${1:?usage: sbatch quick_eval.sbatch MODEL OUT_DIR [quick_eval.py flags]}"
OUT="${2:?usage: sbatch quick_eval.sbatch MODEL OUT_DIR [quick_eval.py flags]}"
shift 2

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python quick_eval.py --model "$MODEL" --n 200 --out "$OUT/quick_eval" "$@"
echo "finished=$(date -Is)"
