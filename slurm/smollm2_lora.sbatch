#!/bin/bash
# SmolLM2-1.7B LoRA SFT with the Gemma settings (r 64, alpha 128, dropout 0.05, lr 1e-4, 2 epochs), then its
# evaluation, all in one job. Model files stay on the node's own disk, so scratch only gets small result files;
# the adapter is copied to the shared team folder. Submit from the code folder:
#   sbatch smollm2_lora.sbatch kodcode
#   sbatch smollm2_lora.sbatch math2
#   SMOKE=1 sbatch --time=0:30:00 smollm2_lora.sbatch kodcode     # 2 steps, 8 problems, copies nothing out
#SBATCH --job-name=smol-lora
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB"
#SBATCH --exclude=atl1-1-03-004-21-0,atl1-1-03-010-30-0,atl1-1-03-011-28-0
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00

set -eo pipefail
DOMAIN="${1:?usage: sbatch smollm2_lora.sbatch kodcode|math2}"
case "$DOMAIN" in kodcode|math2) ;; *) echo "unknown domain $DOMAIN" >&2; exit 2 ;; esac

cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate ~/scratch/conda-envs/cs7643
export HF_HOME="$HOME/scratch/hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

WORK="${TMPDIR:-/tmp}/smol-lora-$SLURM_JOB_ID"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_DATASETS_CACHE="$WORK/hf-datasets"
SHARED=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo/sft/smollm2-lora-$DOMAIN
RUN="runs/smollm2-lora/sft-$DOMAIN"
N=500
SAMPLED=200
EXTRA=()
if [ -n "$SMOKE" ]; then
  N=8
  SAMPLED=4
  EXTRA=(--max_train_rows 64 --max_steps 2)
  RUN="$WORK/smoke-run"
  SHARED="$WORK/smoke-shared"
fi

echo "job=$SLURM_JOB_ID node=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$WORK"
if [ "$(df --output=avail -BG "$WORK" | tail -1 | tr -dc 0-9)" -lt 25 ]; then
  echo "less than 25 GB free on the node's disk" >&2
  exit 1
fi

# SmolLM2's layers are model.layers.*, with no "language_model" in the name, so the Gemma pattern matches nothing
python train_sft.py --domain "$DOMAIN" --model HuggingFaceTB/SmolLM2-1.7B --max_length 1024 \
  --lora_r 64 --lr 1e-4 --epochs 2 \
  --lora_targets '.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)' \
  --output_dir "$WORK/sft" "${EXTRA[@]}"

# Keep the adapter before the evaluations, so a later failure cannot lose it
mkdir -p "$SHARED" "$RUN"
cp "$WORK"/sft/adapter/* "$SHARED"/
cp "$WORK/sft/run_info.json" "$SHARED"/
cp "$WORK/sft/run_info.json" "$RUN"/
cp "$WORK"/sft/checkpoint-*/trainer_state.json "$SHARED"/
for f in "$WORK"/sft/adapter/*; do cmp "$f" "$SHARED/$(basename "$f")"; done
du -sh "$WORK"/sft/*

if [ "$DOMAIN" = kodcode ]; then
  OUT=runs/kodcode/smollm2-lora-b1
  [ -n "$SMOKE" ] && OUT="$WORK/eval"
  python func_eval.py --reference --data kodcode --out "$OUT/reference"
  python func_eval.py --model "$WORK/sft/final" --data kodcode --verified "$OUT/reference/outputs.jsonl" \
    --stop_at_fence --out "$OUT" --n "$N"
else
  OUT=runs/math2/smollm2-lora-b1
  PK=runs/mpassk2/smollm2-lora-b1-mixed
  if [ -n "$SMOKE" ]; then OUT="$WORK/eval"; PK="$WORK/passk"; fi
  python quick_eval.py --model "$WORK/sft/final" --domain math2 --n "$N" --out "$OUT/quick_eval"
  # GRPO-signal check, same settings as mpassk.sbatch
  python quick_eval.py --model "$WORK/sft/final" --domain math2 --n "$SAMPLED" --shuffle --n_samples 16 \
    --temperature 0.8 --batch_size 4 --max_new_tokens 768 --out "$PK"
fi
echo "finished=$(date -Is)"
