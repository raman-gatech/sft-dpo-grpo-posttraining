#!/bin/bash
# Greedy accuracy on a function-style code slice (acecode or kodcode) for any model.
# Data comes from prep_func_data.py (data/processed/<data>/test.jsonl). Submit from the code folder:
#   sbatch func_eval.sbatch google/gemma-4-E4B acecode runs/func/gemma-e4b-acecode-b0
# Each job first runs the stored reference programs to find the problems this runner can judge.
# Results land in <out>/summary.json. Extra flags go to func_eval.py, e.g. --n 8 for a smoke test.
#SBATCH --job-name=feval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=1:00:00

set -eo pipefail
MODEL="${1:?usage: sbatch func_eval.sbatch MODEL DATA OUT_DIR [func_eval.py flags]}"
DATA="${2:?usage: sbatch func_eval.sbatch MODEL DATA OUT_DIR [func_eval.py flags]}"
OUT="${3:?usage: sbatch func_eval.sbatch MODEL DATA OUT_DIR [func_eval.py flags]}"
shift 3

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python func_eval.py --reference --data "$DATA" --out "$OUT/reference"
python func_eval.py --model "$MODEL" --data "$DATA" --verified "$OUT/reference/outputs.jsonl" \
    --stop_at_fence --out "$OUT" "$@"
echo "finished=$(date -Is)"
