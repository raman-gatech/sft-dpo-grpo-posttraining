#!/bin/bash
# Sampled pass@k on the verified CodeContests test problems (needs runs/eval-code/b1/reference from code_eval.sbatch):
#   sbatch passk.sbatch runs/sft-code/final runs/passk/smollm2-b1
#   sbatch passk.sbatch runs/gemma-e4b/sft-code/final runs/passk/gemma-e4b-b1
# 32 samples per problem at temperature 0.8. Results: <out>/summary.json (pass@1/4/8/16/32).
# Extra flags go to code_eval.py, e.g. --n 4 --n_samples 4 for a smoke test.
#SBATCH --job-name=passk
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00

set -eo pipefail
MODEL="${1:?usage: sbatch passk.sbatch MODEL OUT_DIR [code_eval.py flags]}"
OUT="${2:?usage: sbatch passk.sbatch MODEL OUT_DIR [code_eval.py flags]}"
shift 2

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python code_eval.py --model "$MODEL" --n_samples 32 --temperature 0.8 --batch_size 2 \
    --max_new_tokens 1024 --stop_at_fence \
    --verified runs/eval-code/b1/reference/outputs.jsonl --only_verified --out "$OUT" "$@"
echo "finished=$(date -Is)"
