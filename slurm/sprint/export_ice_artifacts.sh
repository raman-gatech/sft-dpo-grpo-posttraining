#!/bin/bash
# Wave 5 (Run on PACE ICE login node before access expires):
#   Bundles all lightweight JSON summaries, training curves (log_history.json), per-problem
#   outputs.jsonl, Phase-1 salvaged DPO/GRPO artifacts, and (optionally) LoRA adapters into a
#   single tarball ready for `scp` / `rsync` to your local machine.
#
# Usage:
#   bash slurm/sprint/export_ice_artifacts.sh                 # lightweight JSON/JSONL archive (~50-200 MB)
#   WITH_ADAPTERS=1 bash slurm/sprint/export_ice_artifacts.sh # also includes Phase-2 LoRA adapters (~2-4 GB)
set -eo pipefail

OUT_ROOT="${OUT_ROOT:-$HOME/scratch/rlvr-v2}"
ARCHIVE="${ARCHIVE:-$HOME/scratch/rlvr_v2_export_$(date +%Y%m%d).tar.gz}"
STAGE="$HOME/scratch/.export_stage_$$"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/rlvr-v2"

echo "=== Collecting lightweight results from $OUT_ROOT ==="
rsync -avm \
  --include='*/' \
  --include='*.json' \
  --include='*.jsonl' \
  --exclude='checkpoint-*' \
  --exclude='*.safetensors' \
  --exclude='*.bin' \
  --exclude='*.pt' \
  --exclude='*' \
  "$OUT_ROOT/" "$STAGE/rlvr-v2/"

if [ -n "${WITH_ADAPTERS:-}" ]; then
  echo "=== Including Phase-2 LoRA adapters ==="
  rsync -avm \
    --include='*/' \
    --include='adapter/***' \
    --exclude='checkpoint-*' \
    --exclude='final/***' \
    --exclude='*' \
    "$OUT_ROOT/" "$STAGE/rlvr-v2/"
fi

echo "=== Writing archive -> $ARCHIVE ==="
tar -czf "$ARCHIVE" -C "$STAGE" rlvr-v2
ls -lh "$ARCHIVE"
echo ""
echo "Copy off ICE to your Mac with:"
echo "  scp <your_gt_user>@login-ice.pace.gatech.edu:$ARCHIVE ~/Downloads/"
