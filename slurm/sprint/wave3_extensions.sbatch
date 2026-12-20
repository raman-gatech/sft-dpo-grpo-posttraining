#!/bin/bash
# Wave 3 (5 parallel GPUs, ~6-8h each): Cross-Domain Math + LoRA vs Full-FT + Iterative Online DPO.
#
# Launch all 5 in parallel (optionally customize RLVR_LOSS / RLVR_BETA after inspecting Wave 2):
#   for key in e4b_math_v2 e4b_math_ctrl smol_code_lora_v2 smol_code_fullft_v2 e4b_code_iter_dpo; do
#     sbatch slurm/sprint/wave3_extensions.sbatch $key
#   done
#
#SBATCH --job-name=w3-ext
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
KEY="${1:?usage: sbatch slurm/sprint/wave3_extensions.sbatch KEY}"

cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/data}"
[ -d "$DATA_DIR/kodcode" ] || DATA_DIR="data/processed"
OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"
RUN="$OUT_ROOT/wave3/$KEY"

# Default to Wave-2 empirical winner (Dr. GRPO + gentle KL beta=0.005, mu=1); overridable via env vars
RLVR_LOSS="${RLVR_LOSS:-dr_grpo}"
RLVR_BETA="${RLVR_BETA:-0.005}"
RLVR_MU="${RLVR_MU:-1}"
RLVR_EPS_HIGH="${RLVR_EPS_HIGH:-0.28}"

WORK="${TMPDIR:-/tmp}/w3-$KEY-$SLURM_JOB_ID"
mkdir -p "$WORK" "$RUN"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"

echo "job=$SLURM_JOB_ID node=$(hostname) key=$KEY started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv

eval_code() {
  python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
  python func_eval.py --model "$1" --data kodcode --data_dir "$DATA_DIR" \
    --verified "$WORK/ref/outputs.jsonl" --stop_at_fence --n 500 --workers 12 --out "$2"
}

eval_math() {
  python quick_eval.py --model "$1" --data_dir "$DATA_DIR" --domain math2 --n 500 --out "$2"
}

case "$KEY" in
  e4b_math_v2)
    # RLVR-v2 on math2 with Big-Math solve_rate curriculum filter [0.15, 0.85]
    python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-math2" --out "$WORK/sft"
    python train_grpo.py \
      --domain math2 --data_dir "$DATA_DIR" --model "$WORK/sft" --output_dir "$WORK/train" --final_dir "$WORK/final" \
      --train_rows 0 --min_solve_rate 0.15 --max_solve_rate 0.85 --epochs 2 --max_steps 600 --max_train_hours 6.3 \
      --batch_size 16 --grad_accum 4 --num_generations 8 --num_iterations "$RLVR_MU" \
      --loss_type "$RLVR_LOSS" --beta "$RLVR_BETA" --epsilon 0.2 --epsilon_high "$RLVR_EPS_HIGH" \
      --mask_truncated_completions --lr 5e-6 --save_steps 200
    cp -r "$WORK/train/adapter" "$RUN/"
    cp "$WORK/train/run_info.json" "$WORK/train/log_history.json" "$WORK/train/train_ids.json" "$RUN/"
    eval_math "$WORK/final" "$RUN/eval"
    ;;

  e4b_math_ctrl)
    # Legacy GRPO scale control on math2 (matched 600-step rollout budget, unfiltered, beta=0.04, mu=1)
    python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-math2" --out "$WORK/sft"
    python train_grpo.py \
      --domain math2 --data_dir "$DATA_DIR" --model "$WORK/sft" --output_dir "$WORK/train" --final_dir "$WORK/final" \
      --train_rows 0 --epochs 2 --max_steps 600 --max_train_hours 6.3 \
      --batch_size 16 --grad_accum 4 --num_generations 8 --num_iterations 1 \
      --loss_type grpo --beta 0.04 --epsilon 0.2 --lr 1e-5 --save_steps 200
    cp -r "$WORK/train/adapter" "$RUN/"
    cp "$WORK/train/run_info.json" "$WORK/train/log_history.json" "$WORK/train/train_ids.json" "$RUN/"
    eval_math "$WORK/final" "$RUN/eval"
    ;;

  smol_code_lora_v2)
    # SmolLM2-1.7B RLVR-v2 with LoRA r=64 (paired with Full-FT below)
    python merge_adapter.py --base HuggingFaceTB/SmolLM2-1.7B --adapter "$TEAM_DIR/sft/smollm2-lora-kodcode" --out "$WORK/sft"
    python train_grpo.py \
      --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" --output_dir "$WORK/train" --final_dir "$WORK/final" \
      --train_rows 0 --epochs 2 --max_steps 600 --max_train_hours 6.3 \
      --batch_size 32 --grad_accum 2 --num_generations 8 --num_iterations "$RLVR_MU" \
      --loss_type "$RLVR_LOSS" --beta "$RLVR_BETA" --epsilon 0.2 --epsilon_high "$RLVR_EPS_HIGH" \
      --mask_truncated_completions --stop_at_fence --lora_r 64 --lr 5e-6 --save_steps 200 --workers 12
    cp -r "$WORK/train/adapter" "$RUN/"
    cp "$WORK/train/run_info.json" "$WORK/train/log_history.json" "$WORK/train/train_ids.json" "$RUN/"
    eval_code "$WORK/final" "$RUN/eval"
    ;;

  smol_code_fullft_v2)
    # SmolLM2-1.7B RLVR-v2 with FULL-PARAMETER RL (--lora_r 0) on identical prompts & steps
    python merge_adapter.py --base HuggingFaceTB/SmolLM2-1.7B --adapter "$TEAM_DIR/sft/smollm2-lora-kodcode" --out "$WORK/sft"
    python train_grpo.py \
      --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" --output_dir "$WORK/train" --final_dir "$WORK/final" \
      --train_rows 0 --epochs 2 --max_steps 600 --max_train_hours 6.3 \
      --batch_size 32 --grad_accum 2 --num_generations 8 --num_iterations "$RLVR_MU" \
      --loss_type "$RLVR_LOSS" --beta "$RLVR_BETA" --epsilon 0.2 --epsilon_high "$RLVR_EPS_HIGH" \
      --mask_truncated_completions --stop_at_fence --lora_r 0 --lr 2e-6 --save_steps 9999 --workers 12
    cp "$WORK/train/run_info.json" "$WORK/train/log_history.json" "$WORK/train/train_ids.json" "$RUN/"
    eval_code "$WORK/final" "$RUN/eval"
    ;;

  e4b_code_iter_dpo)
    # Iterative Online DPO (Rounds 1 -> 2) on Gemma 4 E4B kodcode (3,000-prompt shared subset)
    python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-kodcode" --out "$WORK/cur_policy"

    # Only start from Phase-1 DPO if its adapter weights are readable; otherwise run clean R1 + R2 from SFT
    START_ROUND=1
    for cand in "$TEAM_DIR/dpo/gemma-e4b-kodcode/adapter" "$TEAM_DIR/dpo/gemma-e4b-kodcode"; do
      if [ -r "$cand/adapter_model.safetensors" ]; then
        echo "Found readable Phase-1 DPO adapter at $cand -> starting Iterative DPO at Round 2"
        python merge_dpo.py --base google/gemma-4-E4B --sft_adapter "$TEAM_DIR/sft/gemma-e4b-kodcode" \
          --dpo_adapter "$cand" --out "$WORK/cur_policy"
        START_ROUND=2
        break
      fi
    done

    for round in $(seq "$START_ROUND" $((START_ROUND + 1))); do
      RDIR="$RUN/round${round}"
      mkdir -p "$RDIR"
      echo "=== Iterative Online DPO Round $round ==="
      python sample_for_dpo.py --model "$WORK/cur_policy" --domain kodcode --split train \
        --data_dir "$DATA_DIR" --subset 3000 --n_samples 8 --batch_size 8 --out "$WORK/r${round}_samples"
      python build_dpo_pairs.py --domain kodcode --split train --data_dir "$DATA_DIR" \
        --samples "$WORK/r${round}_samples/samples*.jsonl" --workers 12 --out "$WORK/r${round}_pairs/train"
      cp "$WORK/r${round}_pairs/train.stats.json" "$RDIR/pairs.stats.json"

      python train_dpo.py --model "$WORK/cur_policy" --domain kodcode \
        --train_pairs "$WORK/r${round}_pairs/train.jsonl" --output_dir "$RDIR" \
        --beta 0.1 --lr 3e-6 --epochs 1 --lora_dropout 0.0

      python merge_dpo.py --model "$WORK/cur_policy" --dpo_adapter "$RDIR/adapter" --out "$WORK/next_policy"
      rm -rf "$WORK/cur_policy"
      mv "$WORK/next_policy" "$WORK/cur_policy"
      eval_code "$WORK/cur_policy" "$RDIR/eval"
    done
    ;;

  *)
    echo "Unknown Wave 3 key: $KEY" >&2
    exit 2
    ;;
esac

echo "finished=$KEY at $(date -Is)"
