#!/bin/bash
# One-time setup on the ICE login node, which has internet (compute nodes may not):
# conda env and the three base models.
#   cd ~/scratch/cs7643-project/code && bash setup_ice.sh
# Add --old-data to also download the first datasets (OpenR1, CodeContests), which the team dropped.
set -eo pipefail
cd "$(dirname "$0")"

module load anaconda3
ENV="$HOME/scratch/conda-envs/cs7643"
if [ ! -d "$ENV" ]; then
  conda create -y -p "$ENV" python=3.11
fi
conda activate "$ENV"

# Same torch build as the working DLT env on ICE
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

export HF_HOME="$HOME/scratch/hf-cache"
hf download HuggingFaceTB/SmolLM2-1.7B
# Jobs run offline, so every base model must be in the cache first.
hf download google/gemma-4-E2B
hf download google/gemma-4-E4B
[ "${1:-}" = --old-data ] || exit 0
# Shard counts match prepare_data.py's defaults (--math_shards 2, --code_shards 10).
# One file at a time: 8 parallel downloads went over the login node's 4 GB and got killed.
hf download open-r1/OpenR1-Math-220k --repo-type dataset --max-workers 1 \
  --include "data/train-0000[0-1]-of-00010.parquet" --local-dir data/raw/openr1
hf download deepmind/code_contests --repo-type dataset --max-workers 1 \
  --include "data/train-0000[0-9]-of-00039-*" --include "data/valid-*" --include "data/test-*" \
  --local-dir data/raw/code_contests
