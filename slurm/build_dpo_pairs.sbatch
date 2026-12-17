#!/bin/bash
# DPO: label samples with the checker and build pairs (build_dpo_pairs.py). CPU only; code samples
#   sbatch build_dpo_pairs.sbatch kodcode train runs/dpo/gemma-e2b-kodcode/samples data/dpo/gemma-e2b-kodcode/train
#   sbatch build_dpo_pairs.sbatch kodcode val   runs/dpo/gemma-e2b-kodcode/val_samples data/dpo/gemma-e2b-kodcode/val
# The samples argument is a folder; every samples*.jsonl in it is used. Extra flags go to build_dpo_pairs.py.
#SBATCH --job-name=dpopairs
#SBATCH --output=/home/hice1/pvirupaksha3/scratch/cs7643-project/code/logs/%x-%j.out
#SBATCH --error=/home/hice1/pvirupaksha3/scratch/cs7643-project/code/logs/%x-%j.err
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1:00:00

set -eo pipefail
echo "script started $(date -Is) on $(hostname)"
DOMAIN="${1:?usage: sbatch build_dpo_pairs.sbatch kodcode|math2 train|val SAMPLES_DIR OUT_PREFIX [flags]}"
SPLIT="${2:?usage: sbatch build_dpo_pairs.sbatch kodcode|math2 train|val SAMPLES_DIR OUT_PREFIX [flags]}"
SAMPLES="${3:?usage: sbatch build_dpo_pairs.sbatch kodcode|math2 train|val SAMPLES_DIR OUT_PREFIX [flags]}"
OUT="${4:?usage: sbatch build_dpo_pairs.sbatch kodcode|math2 train|val SAMPLES_DIR OUT_PREFIX [flags]}"
shift 4

cd "$SLURM_SUBMIT_DIR"
# The env's own python directly: no module load / conda activate, which can stall on a node
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
python build_dpo_pairs.py --domain "$DOMAIN" --split "$SPLIT" --samples "$SAMPLES"/samples*.jsonl \
  --out "$OUT" --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "finished=$(date -Is)"
