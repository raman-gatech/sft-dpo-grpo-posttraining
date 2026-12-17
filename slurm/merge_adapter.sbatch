#!/bin/bash
# Merge a LoRA adapter into its base model on a CPU node. See merge_adapter.py. Submit from the code folder:
#   sbatch merge_adapter.sbatch google/gemma-4-E4B runs/gemma-e4b/sft-math2/adapter runs/gemma-e4b/sft-math2/final
#SBATCH --job-name=merge
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0:40:00

set -eo pipefail
BASE="${1:?usage: sbatch merge_adapter.sbatch BASE_MODEL ADAPTER_DIR OUT_DIR}"
ADAPTER="${2:?usage: sbatch merge_adapter.sbatch BASE_MODEL ADAPTER_DIR OUT_DIR}"
OUT="${3:?usage: sbatch merge_adapter.sbatch BASE_MODEL ADAPTER_DIR OUT_DIR}"

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
python merge_adapter.py --base "$BASE" --adapter "$ADAPTER" --out "$OUT"
ls -la "$OUT"
echo "finished=$(date -Is)"
