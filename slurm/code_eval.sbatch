#!/bin/bash
# pass@1 on the 165-problem CodeContests test split for any model. Submit from the code folder:
#   sbatch code_eval.sbatch runs/sft-code/final runs/eval-code/b1          # B1, SFT
#   sbatch code_eval.sbatch HuggingFaceTB/SmolLM2-1.7B runs/eval-code/b0   # B0, base model
# Each job first runs the dataset's own solutions to find the problems this runner can judge.
# Results land in <out>/summary.json.
#SBATCH --job-name=ceval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00

set -eo pipefail
MODEL="${1:?usage: sbatch code_eval.sbatch MODEL OUT_DIR [code_eval.py flags]}"
OUT="${2:?usage: sbatch code_eval.sbatch MODEL OUT_DIR [code_eval.py flags]}"
shift 2

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python code_eval.py --reference --out "$OUT/reference"
python code_eval.py --model "$MODEL" --verified "$OUT/reference/outputs.jsonl" --out "$OUT" "$@"
echo "finished=$(date -Is)"
