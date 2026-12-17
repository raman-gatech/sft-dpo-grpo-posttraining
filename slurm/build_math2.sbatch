#!/bin/bash
# Build the Big-Math x NuminaMath math split ('math2') on a CPU node. See prepare_bigmath.py. Submit from the code folder:
#   sbatch build_math2.sbatch
#SBATCH --job-name=math2build
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
python prepare_bigmath.py "$@"
echo "finished=$(date -Is)"
