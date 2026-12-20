#!/bin/bash
# Wave 2 (5 parallel GPUs, ~6-8h each): Controlled Single-Variable RLVR Ablation Ladder
# on Flagship Gemma 4 E4B (kodcode).
#
# Launch all 5 runs in parallel (run mine_active_e4b_code in Wave 1 first for Run D):
#   for key in A_scale B_drgrpo C_dapo D_active E_dense; do
#     sbatch slurm/sprint/wave2_ablation.sbatch $key
#   done
#
# Every run starts from identical merged sft/gemma-e4b-kodcode, seed 7643, max_steps=1000
# (or clean walltime stop at 7.5h), then evaluates on all 500 held-out kodcode test problems.
#
#SBATCH --job-name=w2-rlvr
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=ice-gpu,coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --time=7:30:00

set -eo pipefail
KEY="${1:?usage: sbatch slurm/sprint/wave2_ablation.sbatch A_scale|B_drgrpo|C_dapo|D_active|E_dense}"

cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/data}"
[ -d "$DATA_DIR/kodcode" ] || DATA_DIR="data/processed"
OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"
RUN="$OUT_ROOT/wave2/e4b_kodcode_$KEY"
ACTIVE_IDS="$OUT_ROOT/active/e4b_kodcode_active_ids.json"

WORK="${TMPDIR:-/tmp}/w2-$KEY-$SLURM_JOB_ID"
mkdir -p "$WORK" "$RUN"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"

echo "job=$SLURM_JOB_ID node=$(hostname) key=$KEY started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Matched 600-rollout-batch (4,800 prompts) budget across the 5-way ablation ladder
COMMON=(
  --domain kodcode
  --data_dir "$DATA_DIR"
  --train_rows 0
  --epochs 2
  --max_train_hours 6.3
  --batch_size 32
  --grad_accum 2
  --num_generations 8
  --stop_at_fence
  --save_steps 200
  --workers 12
)

case "$KEY" in
  A_scale)
    # Control: Phase-1 legacy GRPO + beta=0.04 + mu=1 (600 rollout batches = 600 steps)
    EXTRA=(--loss_type grpo --beta 0.04 --num_iterations 1 --max_steps 600 --lr 3e-6 --code_reward_mode binary)
    ;;
  B_drgrpo)
    # Delta vs A: Dr. GRPO unbiased loss + low KL (beta=0.005, 600 rollout batches = 600 steps)
    EXTRA=(--loss_type dr_grpo --beta 0.005 --num_iterations 1 --max_steps 600 --lr 5e-6 --code_reward_mode binary)
    ;;
  C_dapo)
    # Delta vs B: DAPO token-level loss + Clip-Higher (0.2/0.28) + mu=2 + beta=0.0 (600 rollout batches = 1200 steps)
    EXTRA=(--loss_type dapo --beta 0.0 --num_iterations 2 --max_steps 1200 --epsilon 0.2 --epsilon_high 0.28
           --mask_truncated_completions --lr 5e-6 --code_reward_mode binary)
    ;;
  D_active)
    # Delta vs C: Pre-filtered active prompts (0 < pass < 8) eliminating zero-variance waste
    [ -f "$ACTIVE_IDS" ] || { echo "Missing $ACTIVE_IDS (run wave1 mine_active_e4b_code first)" >&2; exit 2; }
    EXTRA=(--loss_type dapo --beta 0.0 --num_iterations 2 --max_steps 1200 --epsilon 0.2 --epsilon_high 0.28
           --mask_truncated_completions --lr 5e-6 --code_reward_mode binary
           --prompt_ids_file "$ACTIVE_IDS" --epochs 4)
    ;;
  E_dense)
    # Delta vs C: Dense fractional unit-test pass-rate reward (removes pytest -x)
    EXTRA=(--loss_type dapo --beta 0.0 --num_iterations 2 --max_steps 1200 --epsilon 0.2 --epsilon_high 0.28
           --mask_truncated_completions --lr 5e-6 --code_reward_mode fractional)
    ;;
  F_drgrpo_dense)
    # Synthesis of B_drgrpo (64.0%, Easy stability) + E_dense (52.7% signal, 50.0% Hard)
    EXTRA=(--loss_type dr_grpo --beta 0.005 --num_iterations 1 --max_steps 600 --lr 5e-6 --code_reward_mode fractional)
    ;;
  G_dapo_kl)
    # Isolates whether C_dapo Easy regression came from beta=0.0 vs DAPO/mu=2 itself
    EXTRA=(--loss_type dapo --beta 0.005 --num_iterations 2 --max_steps 1200 --epsilon 0.2 --epsilon_high 0.28
           --mask_truncated_completions --lr 5e-6 --code_reward_mode binary)
    ;;
  *)
    echo "Unknown Wave 2 key: $KEY" >&2
    exit 2
    ;;
esac

python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-kodcode" --out "$WORK/sft"

# Train on node-local NVMe ($WORK/train) so intermediate checkpoints never hit shared scratch quota
python train_grpo.py \
  --model "$WORK/sft" \
  --output_dir "$WORK/train" \
  --final_dir "$WORK/final" \
  "${COMMON[@]}" "${EXTRA[@]}"

# Persist lightweight logs + final LoRA adapter (~560 MB) to scratch before evaluation
cp -r "$WORK/train/adapter" "$RUN/"
cp "$WORK/train/run_info.json" "$WORK/train/log_history.json" "$WORK/train/train_ids.json" "$RUN/"

# Evaluate on all 500 held-out KodCode test problems
python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
python func_eval.py --model "$WORK/final" --data kodcode --data_dir "$DATA_DIR" \
  --verified "$WORK/ref/outputs.jsonl" --stop_at_fence --n 500 --workers 12 --out "$RUN/eval"

echo "finished=$KEY at $(date -Is)"
