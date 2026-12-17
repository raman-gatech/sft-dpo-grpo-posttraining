#!/bin/bash
# Evaluate a DPO model on the 500 test problems with the same scripts and settings as the SFT evaluation.
# Merges SFT adapter + DPO adapter into the base model on the node's own disk (nothing big goes to scratch), runs the
# Step 3 evaluation, and leaves only summary.json / outputs.jsonl in runs/dpo/<NAME>/eval. Submit from the code folder:
#   S=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo
#   sbatch dpo_eval.sbatch gemma-e2b-math2 google/gemma-4-E2B $S/sft/gemma-e2b-math2 math2
# Control run, to check this pipeline reproduces the SFT score: SFT_ONLY=1 sbatch dpo_eval.sbatch ... (no DPO adapter; writes runs/dpo/<NAME>/eval_sft)
# Validation-split eval (to choose a learning rate without touching the test set): SPLIT=val sbatch dpo_eval.sbatch ... (200 val problems; writes runs/dpo/<NAME>/eval_val)
# Compare with the SFT model you started from, not with the base model.
# Once, before the first submit: mkdir -p ~/scratch/cs7643-project/code/logs   (Slurm opens the log files before the script runs; a missing folder fails the job at once with no output)
#SBATCH --job-name=dpoeval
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
#SBATCH --time=1:30:00

set -eo pipefail
echo "script started $(date -Is) on $(hostname)"
U="usage: sbatch dpo_eval.sbatch NAME BASE_MODEL SFT_ADAPTER_DIR kodcode|math2 [eval flags]"
NAME="${1:?$U}"; BASE="${2:?$U}"; ADAPTER="${3:?$U}"; DOMAIN="${4:?$U}"
shift 4

cd "$SLURM_SUBMIT_DIR"
# The env's own python directly: no module load / conda activate, which can stall on a node
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

WORK="${TMPDIR:-/tmp}/dpo-eval-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
OUT="runs/dpo/$NAME/eval"
DPO_ARG=(--dpo_adapter "runs/dpo/$NAME/adapter")
if [ -n "$SFT_ONLY" ]; then OUT="runs/dpo/$NAME/eval_sft"; DPO_ARG=(); fi
SPLIT_ARG=(--split test); N=500
if [ "$SPLIT" = val ]; then SPLIT_ARG=(--split val); N=200; OUT="$OUT"_val; fi

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$WORK"
python merge_dpo.py --base "$BASE" --sft_adapter "$ADAPTER" "${DPO_ARG[@]}" --out "$WORK/model"

if [ "$DOMAIN" = kodcode ]; then
  python func_eval.py --reference --data kodcode "${SPLIT_ARG[@]}" --out "$OUT/reference"
  python func_eval.py --model "$WORK/model" --data kodcode --verified "$OUT/reference/outputs.jsonl" \
    --stop_at_fence "${SPLIT_ARG[@]}" --out "$OUT" --n "$N" "$@"
else
  python quick_eval.py --model "$WORK/model" --domain math2 "${SPLIT_ARG[@]}" --n "$N" --out "$OUT/quick_eval" "$@"
fi
echo "finished=$(date -Is)"
