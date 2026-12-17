#!/bin/bash
# GRPO for one SFT model, then its 500-problem test, all in one job. Submit from the code folder:
#   sbatch grpo.sbatch gemma-e4b-math2
#   sbatch grpo.sbatch smollm2-lora-kodcode
#   SMOKE=1 sbatch --time=0:45:00 grpo.sbatch smollm2-lora-math2            # 2 steps, 8 test problems, copies nothing out
#   TIMING=1 sbatch --time=2:00:00 grpo.sbatch gemma-e4b-math2 --max_steps 20   # speed test: no test, copies nothing out
#   CHECK_SFT=1 sbatch grpo.sbatch gemma-e2b-kodcode                        # also re-test the starting SFT model first
# NAME is a folder in the team sft/ folder: smollm2-lora-*, gemma-e2b-*, gemma-e4b-*, ending in math2 or kodcode.
# Extra flags go to train_grpo.py. The merged models live on the node's own disk. Everything else (checkpoints,
# adapter, logs, test results) goes to a personal copy of the team folder layout, ~/scratch/sft-dpo-grpo/grpo/NAME,
# so re-submitting the same command after a timeout resumes. SHARE=1 also copies the results to the team
# grpo/NAME folder (it holds the reported runs since Dec 1, so only do that on purpose).
#SBATCH --job-name=grpo
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=64G
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00

set -eo pipefail
NAME="${1:?usage: sbatch grpo.sbatch NAME [train_grpo.py flags]}"
shift

case "$NAME" in
  smollm2-lora-*) BASE=HuggingFaceTB/SmolLM2-1.7B
    # SmolLM2's layers are model.layers.*, with no "language_model" in the name, so the Gemma pattern matches nothing
    TARGETS=(--lora_targets '.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)') ;;
  gemma-e2b-*) BASE=google/gemma-4-E2B; TARGETS=() ;;
  gemma-e4b-*) BASE=google/gemma-4-E4B; TARGETS=() ;;
  *) echo "unknown model in $NAME" >&2; exit 2 ;;
esac
case "$NAME" in
  *-math2) DOMAIN=math2 ;;
  *-kodcode) DOMAIN=kodcode ;;
  *) echo "unknown dataset in $NAME" >&2; exit 2 ;;
esac

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
# generate() grows its cache step by step; without this the freed pieces fragment and the GPU looks full
export PYTORCH_ALLOC_CONF=expandable_segments:True

WORK="${TMPDIR:-/tmp}/grpo-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"
TEAM=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo
MINE="$HOME/scratch/sft-dpo-grpo"
RUN="$MINE/grpo/$NAME"
SHARED=""
if [ -n "$SHARE" ]; then SHARED="$TEAM/grpo/$NAME"; fi
N=500
EXTRA=()
if [ -n "$TIMING" ]; then
  RUN="$MINE/grpo-timing/$NAME"
fi
if [ -n "$SMOKE" ]; then
  N=8
  EXTRA=(--train_rows 16 --max_steps 2 --save_steps 1)
  RUN="$WORK/smoke-run"
  SHARED=""
fi

echo "job=$SLURM_JOB_ID node=$(hostname) name=$NAME started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$WORK"
if [ "$(df --output=avail -BG "$WORK" | tail -1 | tr -dc 0-9)" -lt 40 ]; then
  echo "less than 40 GB free on the node's disk" >&2
  exit 1
fi

# 1. Starting model: the team SFT adapter merged into its base model
python merge_adapter.py --base "$BASE" --adapter "$TEAM/sft/$NAME" --out "$WORK/sft"

evaluate() {  # evaluate MODEL OUT
  if [ "$DOMAIN" = kodcode ]; then
    [ -f "$WORK/reference/outputs.jsonl" ] || python func_eval.py --reference --data kodcode --out "$WORK/reference"
    python func_eval.py --model "$1" --data kodcode --verified "$WORK/reference/outputs.jsonl" \
      --stop_at_fence --n "$N" --out "$2"
  else
    python quick_eval.py --model "$1" --domain math2 --n "$N" --out "$2"
  fi
}

# 2. Optional: the starting model should score what RESULTS.md says
if [ -n "$CHECK_SFT" ]; then
  evaluate "$WORK/sft" "$RUN/sft-check"
fi

# 3. GRPO
python train_grpo.py --domain "$DOMAIN" --model "$WORK/sft" --output_dir "$RUN" --final_dir "$WORK/final" \
  "${TARGETS[@]}" "${EXTRA[@]}" "$@"

if [ -n "$TIMING" ]; then
  echo "timing run, kept in $RUN only; finished=$(date -Is)"
  exit 0
fi

# 4. Test on the 500 test problems, same commands as the SFT results
evaluate "$WORK/final" "$RUN/eval"

# 5. Only with SHARE=1: copy the adapter, logs and test results to the team folder
if [ -n "$SHARED" ]; then
  mkdir -p "$SHARED"
  cp -r "$RUN/adapter" "$RUN/eval" "$SHARED"/
  cp "$RUN/run_info.json" "$RUN/log_history.json" "$RUN/train_ids.json" "$SHARED"/
  if [ -d "$RUN/sft-check" ]; then cp -r "$RUN/sft-check" "$SHARED"/; fi
  for f in "$RUN"/adapter/*; do
    if [ -f "$f" ]; then cmp "$f" "$SHARED/adapter/$(basename "$f")"; fi
  done
fi
du -sh "$RUN"
echo "results in $RUN; finished=$(date -Is)"
