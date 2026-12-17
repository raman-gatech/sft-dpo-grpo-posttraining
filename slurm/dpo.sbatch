#!/bin/bash
# DPO: train a LoRA adapter on top of the SFT model (train_dpo.py). The SFT adapter comes from the shared folder.
# Reads <pairs_dir>/train.jsonl and <pairs_dir>/val.jsonl; writes runs/dpo/<NAME>/adapter (small). Submit from the code folder:
#   S=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo
#   sbatch dpo.sbatch gemma-e2b-math2 google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2 data/dpo/gemma-e2b-math2
#   sbatch --time=0:30:00 dpo.sbatch smoke google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2 data/dpo/gemma-e2b-math2 --max_train_rows 32 --max_steps 2
# Extra flags go to train_dpo.py (--lr, --epochs, --beta, ...). Add --save_steps N to checkpoint every N steps (default: none; a re-submit then resumes from the last one).
# Once, before the first submit: mkdir -p ~/scratch/cs7643-project/code/logs   (Slurm opens the log files before the script runs; a missing folder fails the job at once with no output)
#SBATCH --job-name=dpo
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
#SBATCH --time=4:00:00

set -eo pipefail
echo "script started $(date -Is) on $(hostname)"
U="usage: sbatch dpo.sbatch NAME BASE_MODEL SFT_ADAPTER_DIR kodcode|math2 PAIRS_DIR [train_dpo.py flags]"
NAME="${1:?$U}"; BASE="${2:?$U}"; ADAPTER="${3:?$U}"; DOMAIN="${4:?$U}"; PAIRS="${5:?$U}"
shift 5

cd "$SLURM_SUBMIT_DIR"
# The env's own python directly: no module load / conda activate, which can stall on a node
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python train_dpo.py --base "$BASE" --sft_adapter "$ADAPTER" --domain "$DOMAIN" \
  --train_pairs "$PAIRS/train.jsonl" --val_pairs "$PAIRS/val.jsonl" --output_dir "runs/dpo/$NAME" "$@"
echo "finished=$(date -Is)"
