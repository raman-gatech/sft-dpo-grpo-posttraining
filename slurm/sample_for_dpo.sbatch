#!/bin/bash
# DPO: sample answers from the SFT model (sample_for_dpo.py). The SFT adapter comes straight from the shared
# folder and is merged into the base model in memory. Use a job array to split problems across GPUs; re-submitting
# resumes. Submit from the code folder:
#   S=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo
#   sbatch --time=0:30:00 sample_for_dpo.sbatch google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2 runs/dpo/gemma-e2b-math2/smoke --n 32
#   sbatch --array=0-3 sample_for_dpo.sbatch google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2 runs/dpo/gemma-e2b-math2/samples --num_shards 4
#   sbatch sample_for_dpo.sbatch google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2 runs/dpo/gemma-e2b-math2/val_samples --split val
# With --array, pass --num_shards equal to the array size (at most 50 jobs submitted at once). Extra flags go to
# sample_for_dpo.py. Time the smoke run first and scale --array / --time from it.
# Once, before the first submit: mkdir -p ~/scratch/cs7643-project/code/logs   (Slurm opens the log files before the script runs; a missing folder fails the job at once with no output)
#SBATCH --job-name=dposample
#SBATCH --output=/home/hice1/pvirupaksha3/scratch/cs7643-project/code/logs/%x-%j.out
#SBATCH --error=/home/hice1/pvirupaksha3/scratch/cs7643-project/code/logs/%x-%j.err
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=coc-gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# GPU: any L40S, A100 or A40 (40 GB or more, bf16). The excludes below skip the MI210 (AMD), RTX 6000 and V100 nodes and 3 problem nodes.
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0,atl1-1-03-010-30-0,atl1-1-01-005-17-0,atl1-1-01-005-19-0,atl1-1-01-005-5-0,atl1-1-01-005-7-0,atl1-1-02-009-31-0,atl1-1-02-009-32-0,atl1-1-02-009-33-0,atl1-1-02-010-31-0,atl1-1-02-010-32-0,atl1-1-02-010-33-0,atl1-1-02-010-34-0,atl1-1-02-010-35-0,atl1-1-02-010-36-0,atl1-1-02-011-31-0,atl1-1-02-011-32-0
#SBATCH --time=2:00:00

set -eo pipefail
echo "script started $(date -Is) on $(hostname)"
U="usage: sbatch sample_for_dpo.sbatch BASE_MODEL SFT_ADAPTER_DIR kodcode|math2 OUT_DIR [flags]"
BASE="${1:?$U}"; ADAPTER="${2:?$U}"; DOMAIN="${3:?$U}"; OUT="${4:?$U}"
shift 4

cd "$SLURM_SUBMIT_DIR"
# The env's own python directly: no module load / conda activate, which can stall on a node
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python sample_for_dpo.py --base "$BASE" --sft_adapter "$ADAPTER" --domain "$DOMAIN" --out "$OUT" \
  --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
echo "finished=$(date -Is)"
