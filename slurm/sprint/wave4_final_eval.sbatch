#!/bin/bash
# Wave 4 (4-5 parallel GPUs, ~2-3h each): Full Deep Evaluation (pass@1..32 + OOD + Forgetting)
# on Phase-2 winners + Systems Throughput Profiling.
#
# Usage:
#   sbatch slurm/sprint/wave4_final_eval.sbatch eval_adapter google/gemma-4-E4B gemma-e4b-kodcode kodcode $HOME/scratch/rlvr-v2/wave2/e4b_kodcode_C_dapo/adapter e4b_code_C_dapo
#   sbatch slurm/sprint/wave4_final_eval.sbatch eval_adapter google/gemma-4-E4B gemma-e4b-math2 math2 $HOME/scratch/rlvr-v2/wave3/e4b_math_v2/adapter e4b_math_v2
#   sbatch slurm/sprint/wave4_final_eval.sbatch profile_systems
#
#SBATCH --job-name=w4-final
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=ice-gpu,coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --time=4:00:00

set -eo pipefail
MODE="${1:?usage: sbatch slurm/sprint/wave4_final_eval.sbatch eval_adapter|profile_systems ...}"

cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
DATA_DIR="${DATA_DIR:-$TEAM_DIR/data}"
[ -d "$DATA_DIR/kodcode" ] || DATA_DIR="data/processed"
OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"

WORK="${TMPDIR:-/tmp}/w4-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"

nvidia-smi --query-gpu=name,memory.total --format=csv

case "$MODE" in
  eval_adapter)
    BASE="${2:?BASE}" SFT_NAME="${3:?SFT_NAME}" DOMAIN="${4:?kodcode|math2}" ADAPTER="${5:?ADAPTER_DIR}" TAG="${6:?TAG}"
    EXTRA_ADAPTER="${7:-}"
    OUT="$OUT_ROOT/wave4/$TAG"
    mkdir -p "$OUT"

    if [ -n "$EXTRA_ADAPTER" ]; then
      python merge_dpo.py --base "$BASE" --sft_adapter "$TEAM_DIR/sft/$SFT_NAME" --dpo_adapter "$ADAPTER" --out "$WORK/mid"
      python merge_dpo.py --model "$WORK/mid" --dpo_adapter "$EXTRA_ADAPTER" --out "$WORK/model"
      rm -rf "$WORK/mid"
    else
      python merge_dpo.py --base "$BASE" --sft_adapter "$TEAM_DIR/sft/$SFT_NAME" --dpo_adapter "$ADAPTER" --out "$WORK/model"
    fi

    if [ "$DOMAIN" = "kodcode" ]; then
      python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
      python func_eval.py --model "$WORK/model" --data kodcode --data_dir "$DATA_DIR" \
        --verified "$WORK/ref/outputs.jsonl" --n 200 --shuffle --n_samples 32 --chunk 16 \
        --batch_size 4 --temperature 0.8 --max_new_tokens 512 --stop_at_fence --workers 12 --out "$OUT/passk_kodcode"
      python ood_eval.py --benchmark humaneval --model "$WORK/model" --ood_dir data/ood --batch_size 16 --workers 12 --out "$OUT/humaneval"
      python ood_eval.py --benchmark mbpp --model "$WORK/model" --ood_dir data/ood --batch_size 16 --workers 12 --out "$OUT/mbpp"
      python quick_eval.py --model "$WORK/model" --data_dir "$DATA_DIR" --domain math2 \
        --n 250 --shuffle --batch_size 16 --out "$OUT/cross_math2"
    else
      python quick_eval.py --model "$WORK/model" --data_dir "$DATA_DIR" --domain math2 \
        --n 200 --shuffle --n_samples 32 --chunk 16 --batch_size 4 --temperature 0.8 \
        --max_new_tokens 768 --out "$OUT/passk_math2"
      python ood_eval.py --benchmark gsm8k --model "$WORK/model" --ood_dir data/ood --n 500 --batch_size 16 --out "$OUT/gsm8k"
      python ood_eval.py --benchmark math500 --model "$WORK/model" --ood_dir data/ood --batch_size 16 --out "$OUT/math500"
      python func_eval.py --reference --data kodcode --data_dir "$DATA_DIR" --out "$WORK/ref"
      python func_eval.py --model "$WORK/model" --data kodcode --data_dir "$DATA_DIR" \
        --verified "$WORK/ref/outputs.jsonl" --n 250 --shuffle --stop_at_fence --workers 12 --out "$OUT/cross_kodcode"
    fi
    ;;

  profile_systems)
    # 10-step wall-clock throughput benchmark comparing Phase-1 batching vs Phase-2 batching + stop_at_fence
    OUT="$OUT_ROOT/wave4/systems_profile"
    mkdir -p "$OUT"
    python merge_adapter.py --base google/gemma-4-E4B --adapter "$TEAM_DIR/sft/gemma-e4b-kodcode" --out "$WORK/sft"

    echo "=== Profile 1: Phase-1 baseline (bs=8, ga=8, no stop_at_fence) ==="
    python train_grpo.py --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" \
      --output_dir "$OUT/p1_bs8_nostop" --train_rows 160 --max_steps 10 --save_steps 999 \
      --batch_size 8 --grad_accum 8 --num_generations 8 --no_merge --workers 12

    echo "=== Profile 2: Phase-2 optimized (bs=16, ga=4, stop_at_fence) ==="
    python train_grpo.py --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" \
      --output_dir "$OUT/p2_bs16_stop" --train_rows 160 --max_steps 10 --save_steps 999 \
      --batch_size 16 --grad_accum 4 --num_generations 8 --stop_at_fence --no_merge --workers 12

    echo "=== Profile 3: Phase-2 saturated (bs=32, ga=2, stop_at_fence) ==="
    python train_grpo.py --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" \
      --output_dir "$OUT/p3_bs32_stop" --train_rows 160 --max_steps 10 --save_steps 999 \
      --batch_size 32 --grad_accum 2 --num_generations 8 --stop_at_fence --no_merge --workers 12

    if python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"; then
      echo "=== Profile 3: Phase-2 + vLLM colocate ==="
      python train_grpo.py --domain kodcode --data_dir "$DATA_DIR" --model "$WORK/sft" \
        --output_dir "$OUT/p3_vllm_colocate" --train_rows 160 --max_steps 10 --save_steps 999 \
        --batch_size 16 --grad_accum 4 --num_generations 8 --stop_at_fence --use_vllm --no_merge --workers 12
    else
      echo "(vLLM not installed in cs7643 env; skipping Profile 3)"
    fi
    ;;

  *)
    echo "Unknown mode: $MODE" >&2
    exit 2
    ;;
esac

echo "finished=$MODE at $(date -Is)"
