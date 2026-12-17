#!/bin/bash
# Sampled pass@k on math, plus how many GRPO groups would carry a learning signal. Submit from the code folder:
#   sbatch mpassk.sbatch runs/sft-math/final runs/mpassk/smollm2-b1
#   sbatch mpassk.sbatch runs/gemma-e4b/sft-math/final runs/mpassk/gemma-e4b-b1
# 16 samples per problem at temperature 0.8 on the first 200 test problems. Results: <out>/summary.json.
# Extra flags go to quick_eval.py, e.g. --n 4 --n_samples 4 for a smoke test.
#SBATCH --job-name=mpassk
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=2:30:00

set -eo pipefail
MODEL="${1:?usage: sbatch mpassk.sbatch MODEL OUT_DIR [quick_eval.py flags]}"
OUT="${2:?usage: sbatch mpassk.sbatch MODEL OUT_DIR [quick_eval.py flags]}"
shift 2

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python quick_eval.py --model "$MODEL" --n 200 --n_samples 16 --temperature 0.8 --batch_size 4 \
    --max_new_tokens 768 --out "$OUT" "$@"
echo "finished=$(date -Is)"
