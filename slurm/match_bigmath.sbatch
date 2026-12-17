#!/bin/bash
# Match Big-Math problems to NuminaMath worked solutions on a CPU node. See match_bigmath_numina.py.
#   sbatch match_bigmath.sbatch --selftest        # pipeline check, needs only NuminaMath
#   sbatch match_bigmath.sbatch --per_source 500  # the real run, needs Big-Math too
#SBATCH --job-name=bmmatch
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
python match_bigmath_numina.py "$@"
echo "finished=$(date -Is)"
