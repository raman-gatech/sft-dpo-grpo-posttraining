#!/bin/bash
# Build the math2 split, then the base-model baselines (B0, 3-shot) for SmolLM2, Gemma E2B and Gemma E4B on its
# 500 test problems. Training waits until the baselines say the split is in a useful range.
#   bash run_math2.sh
# Results: runs/math2/<model>-b0/quick_eval/summary.json
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
submit() { sbatch --parsable "$@"; }

BUILD=$(submit build_math2.sbatch)
after="--dependency=afterok:$BUILD"
B0_S=$(submit $after --time=1:30:00 quick_eval.sbatch HuggingFaceTB/SmolLM2-1.7B runs/math2/smollm2-b0 --domain math2 --n 500 --fewshot 3)
B0_2=$(submit $after --time=1:30:00 quick_eval.sbatch google/gemma-4-E2B runs/math2/gemma-e2b-b0 --domain math2 --n 500 --fewshot 3)
B0_4=$(submit $after --time=1:30:00 quick_eval.sbatch google/gemma-4-E4B runs/math2/gemma-e4b-b0 --domain math2 --n 500 --fewshot 3)
echo "build=$BUILD b0=$B0_S,$B0_2,$B0_4"
