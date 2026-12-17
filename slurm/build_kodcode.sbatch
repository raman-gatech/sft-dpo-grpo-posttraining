#!/bin/bash
# Build the KodCode code split on a CPU node: sample candidates, run every reference solution through
# the runner, then split into train / val / test. See prepare_kodcode.py. Submit from the code folder:
#   hf download KodCode/KodCode-V1 --repo-type dataset --include "data/train-*" --local-dir data/raw/kodcode
#   sbatch build_kodcode.sbatch
#SBATCH --job-name=kodbuild
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
python prepare_kodcode.py candidates
python func_eval.py --reference --data kodcode_candidates --workers 16 --out runs/kodcode/reference
python prepare_kodcode.py split --verified runs/kodcode/reference/outputs.jsonl
echo "finished=$(date -Is)"
