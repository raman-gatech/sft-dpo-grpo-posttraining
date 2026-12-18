#!/bin/bash
# Wave 0 (Run on PACE ICE login node):
#   1. Salvage missing Phase-1 artifacts (DPO JSONs, GRPO log_history & outputs) read-only from TEAM_DIR.
#   2. Cache external OOD benchmarks (GSM8K, MATH-500, HumanEval, MBPP) to data/ood/ for offline GPUs.
#   3. Create logs/ directory and print next sbatch commands.
#
# Usage:
#   TEAM_DIR=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo bash slurm/sprint/wave0_setup.sh
set -eo pipefail

TEAM_DIR="${TEAM_DIR:-/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo}"
OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"
SALVAGE="$OUT_ROOT/phase1_salvage"

export PATH="$HOME/scratch/conda-envs/cs7643/bin:$PATH"
export HF_HOME="${HF_HOME:-$HOME/scratch/hf-cache}"
export PYTHONUNBUFFERED=1

mkdir -p logs data/ood data/active "$SALVAGE"

echo "=== [Wave 0.1] Inspecting TEAM_DIR: $TEAM_DIR ==="
if [ -d "$TEAM_DIR" ]; then
  ls -la "$TEAM_DIR"
  for sub in dpo grpo grpo-6h-limit sft data; do
    if [ -d "$TEAM_DIR/$sub" ]; then
      echo "--- $TEAM_DIR/$sub ---"
      ls -la "$TEAM_DIR/$sub" | head -n 30
    fi
  done

  echo "=== [Wave 0.2] Salvaging lightweight Phase-1 JSON/JSONL artifacts (read-only) ==="
  rsync -avm \
    --include='*/' \
    --include='*.json' \
    --include='*.jsonl' \
    --exclude='checkpoint-*' \
    --exclude='*.safetensors' \
    --exclude='*.bin' \
    --exclude='*.pt' \
    --exclude='*' \
    "$TEAM_DIR/dpo/" "$SALVAGE/dpo/" 2>/dev/null || echo "(note: $TEAM_DIR/dpo not found or different layout)"

  rsync -avm \
    --include='*/' \
    --include='run_info.json' \
    --include='log_history.json' \
    --include='train_ids.json' \
    --include='summary.json' \
    --include='outputs.jsonl' \
    --exclude='*' \
    "$TEAM_DIR/grpo/" "$SALVAGE/grpo/" 2>/dev/null || echo "(note: $TEAM_DIR/grpo not found)"

  rsync -avm \
    --include='*/' \
    --include='manifest.json' \
    --exclude='*' \
    "$TEAM_DIR/data/" "$SALVAGE/data_manifests/" 2>/dev/null || true

  echo "Salvaged Phase-1 JSON/JSONL count: $(find "$SALVAGE" -type f | wc -l)"
else
  echo "WARNING: TEAM_DIR=$TEAM_DIR not found; set TEAM_DIR env var if different."
fi

echo "=== [Wave 0.3] Downloading & normalizing OOD benchmarks to data/ood/ ==="
python ood_eval.py --download_only --ood_dir data/ood

echo ""
echo "=== Wave 0 Login Setup Complete ==="
echo "Next step 1 (10 min smoke test on 1 GPU):"
echo "  sbatch slurm/sprint/wave0_smoke.sbatch"
echo ""
echo "Next step 2 (Wave 1: 5 parallel GPUs on Phase-1 checkpoints + active prompt mining):"
echo "  for task in passk_e4b_math passk_e4b_code passk_smol_code ood_e4b_math ood_e4b_code mine_active_e4b_code; do"
echo "    sbatch slurm/sprint/wave1_eval.sbatch \$task"
echo "  done"
