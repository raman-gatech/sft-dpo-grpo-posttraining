#!/bin/bash
# Copy this folder to ICE, or pull results and the shared data split back.
#   ./sync.sh push   # Mac -> ICE (code only)
#   ./sync.sh pull   # ICE -> Mac (data/processed, logs, run summaries; no model weights)
set -euo pipefail

# "ice" is an SSH alias in ~/.ssh/config. Without one, set ICE_HOST=yourname@login-ice.pace.gatech.edu
REMOTE="${ICE_HOST:-ice}"
DEST="${ICE_DEST:-scratch/cs7643-project/code}"
cd "$(dirname "$0")"

case "${1:-}" in
  push)
    ssh "$REMOTE" "mkdir -p $DEST"
    rsync -avz --exclude .git --exclude runs --exclude models --exclude logs --exclude data --exclude __pycache__ --exclude .DS_Store \
      ./ "$REMOTE:$DEST/"
    ;;
  pull)
    mkdir -p data
    rsync -avz "$REMOTE:$DEST/data/processed" data/
    rsync -avz --exclude 'checkpoint-*' --exclude '*.safetensors' --exclude '*.bin' \
      "$REMOTE:$DEST/runs" "$REMOTE:$DEST/logs" ./
    ;;
  *)
    echo "usage: $0 push|pull" >&2
    exit 2
    ;;
esac
