#!/bin/bash
# Wave 0 GPU Pre-Flight (10-15 min, 1 GPU):
#   Verifies TRL 1.17 flags (DAPO, Clip-Higher, num_iterations=2, stop_at_fence, fractional pytest),
#   checks whether vLLM is installed, and runs a 2-step smoke test on Gemma 4 E4B kodcode.
#
# Usage: sbatch slurm/sprint/wave0_smoke.sbatch
#SBATCH --job-name=w0-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=ice-gpu,coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=0:30:00

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/data}"
[ -d "$DATA_DIR/kodcode" ] || DATA_DIR="data/processed"

WORK="${TMPDIR:-/tmp}/w0-smoke-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"

echo "=== GPU & Environment Probe ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import inspect, importlib.util, torch, transformers, trl, peft
from trl import GRPOConfig
params = sorted(inspect.signature(GRPOConfig.__init__).parameters)
print("torch:", torch.__version__, "transformers:", transformers.__version__, "trl:", trl.__version__, "peft:", peft.__version__)
print("vllm installed:", importlib.util.find_spec("vllm") is not None)
for key in ("loss_type", "num_iterations", "epsilon_high", "scale_rewards", "mask_truncated_completions",
            "generation_batch_size", "generation_kwargs", "use_vllm", "vllm_mode"):
    print(f"  GRPOConfig.{key}: {'YES' if key in params else 'NO'}")
PY

echo "=== Merging E4B KodCode SFT in $WORK ==="
python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-kodcode" --out "$WORK/sft"

echo "=== 2-Step RLVR-v2 Smoke Test (DAPO + Clip-Higher + mu=2 + stop_at_fence + fractional) ==="
python train_grpo.py \
  --domain kodcode \
  --data_dir "$DATA_DIR" \
  --model "$WORK/sft" \
  --output_dir "$WORK/smoke_out" \
  --train_rows 32 \
  --max_steps 2 \
  --save_steps 2 \
  --batch_size 16 \
  --grad_accum 4 \
  --num_generations 8 \
  --num_iterations 2 \
  --loss_type dapo \
  --beta 0.0 \
  --epsilon 0.2 \
  --epsilon_high 0.28 \
  --mask_truncated_completions \
  --stop_at_fence \
  --code_reward_mode fractional \
  --lr 5e-6 \
  --no_merge

echo "=== Smoke Test Passed Cleanly ==="
