#!/bin/bash
# Wave 1 (5-6 parallel GPUs, ~2-3h each): Deep Evaluation of Existing Phase-1 Checkpoints + Active Prompt Mining.
#
# Tasks:
#   sbatch slurm/sprint/wave1_eval.sbatch passk_e4b_math
#   sbatch slurm/sprint/wave1_eval.sbatch passk_e4b_code
#   sbatch slurm/sprint/wave1_eval.sbatch passk_smol_code
#   sbatch slurm/sprint/wave1_eval.sbatch ood_e4b_math
#   sbatch slurm/sprint/wave1_eval.sbatch ood_e4b_code
#   sbatch slurm/sprint/wave1_eval.sbatch mine_active_e4b_code
#
#SBATCH --job-name=w1-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=ice-gpu,coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --time=5:00:00

set -eo pipefail
TASK="${1:?usage: sbatch slurm/sprint/wave1_eval.sbatch TASK}"

cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/data}"
[ -d "$DATA_DIR/kodcode" ] || DATA_DIR="data/processed"
OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"
OUT="$OUT_ROOT/wave1/$TASK"
mkdir -p "$OUT"

WORK="${TMPDIR:-/tmp}/w1-$TASK-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"

echo "job=$SLURM_JOB_ID node=$(hostname) task=$TASK started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Helper: locate a Stage-2 adapter in TEAM_DIR/<method>/<name>[/adapter] (also tries without -lora for DPO)
find_adapter() {
  local method="$1" name="$2" alt="${2/-lora/}"
  for cand in \
    "$TEAM_DIR/$method/$name/adapter" \
    "$TEAM_DIR/$method/$name" \
    "$TEAM_DIR/$method/$alt/adapter" \
    "$TEAM_DIR/$method/$alt"; do
    if [ -f "$cand/adapter_config.json" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

# Helper: materialize merged checkpoint into $WORK/cur_model (overwriting previous to save local disk)
build_model() {
  local base="$1" sft_name="$2" stage="$3"
  rm -rf "$WORK/cur_model"
  case "$stage" in
    base)
      echo "$base" ;;
    sft)
      python merge_adapter.py --base "$base" --adapter "$TEAM_DIR/sft/$sft_name" --out "$WORK/cur_model" >&2
      echo "$WORK/cur_model" ;;
    dpo|grpo)
      local adp
      if ! adp="$(find_adapter "$stage" "$sft_name")"; then
        echo "SKIP"
        return 0
      fi
      python merge_dpo.py --base "$base" --sft_adapter "$TEAM_DIR/sft/$sft_name" \
        --dpo_adapter "$adp" --out "$WORK/cur_model" >&2
      echo "$WORK/cur_model" ;;
  esac
}

case "$TASK" in
  passk_e4b_math)
    for stage in base sft dpo grpo; do
      MODEL="$(build_model google/gemma-4-E4B gemma-e4b-math2 "$stage")"
      [ "$MODEL" = "SKIP" ] && { echo "Skipping $stage (adapter not found)"; continue; }
      FEW=$([ "$stage" = "base" ] && echo 3 || echo 0)
      python quick_eval.py --model "$MODEL" --data_dir "$DATA_DIR" --domain math2 \
        --n 200 --shuffle --n_samples 32 --chunk 16 --batch_size 4 --temperature 0.8 \
        --max_new_tokens 768 --fewshot "$FEW" --out "$OUT/$stage"
    done
    ;;

  passk_e4b_code)
    python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
    for stage in base sft dpo grpo; do
      MODEL="$(build_model google/gemma-4-E4B gemma-e4b-kodcode "$stage")"
      [ "$MODEL" = "SKIP" ] && { echo "Skipping $stage (adapter not found)"; continue; }
      FEW=$([ "$stage" = "base" ] && echo 2 || echo 0)
      python func_eval.py --model "$MODEL" --data kodcode --data_dir "$DATA_DIR" \
        --verified "$WORK/ref/outputs.jsonl" --n 200 --shuffle --n_samples 32 --chunk 16 \
        --batch_size 4 --temperature 0.8 --max_new_tokens 512 --stop_at_fence \
        --fewshot "$FEW" --workers 12 --out "$OUT/$stage"
    done
    ;;

  passk_smol_code)
    python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
    for stage in base sft dpo grpo; do
      MODEL="$(build_model HuggingFaceTB/SmolLM2-1.7B smollm2-lora-kodcode "$stage")"
      [ "$MODEL" = "SKIP" ] && { echo "Skipping $stage (adapter not found)"; continue; }
      FEW=$([ "$stage" = "base" ] && echo 2 || echo 0)
      python func_eval.py --model "$MODEL" --data kodcode --data_dir "$DATA_DIR" \
        --verified "$WORK/ref/outputs.jsonl" --n 200 --shuffle --n_samples 32 --chunk 16 \
        --batch_size 8 --temperature 0.8 --max_new_tokens 512 --stop_at_fence \
        --fewshot "$FEW" --workers 12 --out "$OUT/$stage"
    done
    ;;

  ood_e4b_math)
    python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
    for stage in base sft dpo grpo; do
      MODEL="$(build_model google/gemma-4-E4B gemma-e4b-math2 "$stage")"
      [ "$MODEL" = "SKIP" ] && { echo "Skipping $stage (adapter not found)"; continue; }
      python ood_eval.py --benchmark gsm8k --model "$MODEL" --ood_dir data/ood --n 500 --batch_size 16 --out "$OUT/$stage/gsm8k"
      python ood_eval.py --benchmark math500 --model "$MODEL" --ood_dir data/ood --batch_size 16 --out "$OUT/$stage/math500"
      # Cross-domain forgetting check: math2-trained checkpoint evaluated on kodcode
      FEW=$([ "$stage" = "base" ] && echo 2 || echo 0)
      python func_eval.py --model "$MODEL" --data kodcode --data_dir "$DATA_DIR" \
        --verified "$WORK/ref/outputs.jsonl" --n 250 --shuffle --stop_at_fence \
        --fewshot "$FEW" --workers 12 --out "$OUT/$stage/cross_kodcode"
    done
    ;;

  ood_e4b_code)
    for stage in base sft dpo grpo; do
      MODEL="$(build_model google/gemma-4-E4B gemma-e4b-kodcode "$stage")"
      [ "$MODEL" = "SKIP" ] && { echo "Skipping $stage (adapter not found)"; continue; }
      FEW=$([ "$stage" = "base" ] && echo 2 || echo 0)
      python ood_eval.py --benchmark humaneval --model "$MODEL" --ood_dir data/ood --fewshot "$FEW" --batch_size 16 --workers 12 --out "$OUT/$stage/humaneval"
      python ood_eval.py --benchmark mbpp --model "$MODEL" --ood_dir data/ood --fewshot "$FEW" --batch_size 16 --workers 12 --out "$OUT/$stage/mbpp"
      # Cross-domain forgetting check: kodcode-trained checkpoint evaluated on math2
      MFEW=$([ "$stage" = "base" ] && echo 3 || echo 0)
      python quick_eval.py --model "$MODEL" --data_dir "$DATA_DIR" --domain math2 \
        --n 250 --shuffle --fewshot "$MFEW" --batch_size 16 --out "$OUT/$stage/cross_math2"
    done
    ;;

  mine_active_e4b_code)
    MODEL="$(build_model google/gemma-4-E4B gemma-e4b-kodcode sft)"
    python mine_active_prompts.py --domain kodcode --data_dir "$DATA_DIR" --model "$MODEL" \
      --n 6000 --n_samples 8 --batch_size 8 --chunk 8 --workers 12 \
      --out "$OUT_ROOT/active/e4b_kodcode_active_ids.json"
    ;;

  *)
    echo "Unknown task: $TASK" >&2
    exit 2
    ;;
esac

echo "finished=$TASK at $(date -Is)"
