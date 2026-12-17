#!/bin/bash
# Submit the whole Gemma pipeline for one model: base-model baselines (B0), LoRA SFT on math and
# code, and the evaluations of the SFT models, which start when their training job succeeds.
#   bash run_gemma.sh gemma-e2b google/gemma-4-E2B 3:00:00
#   bash run_gemma.sh gemma-e4b google/gemma-4-E4B 5:00:00
# Results land in runs/<NAME>/: b0, b1 (math, in quick_eval/), eval-code-b0, eval-code-b1.
set -eo pipefail
NAME="${1:?usage: bash run_gemma.sh NAME MODEL TRAIN_TIME}"
MODEL="${2:?usage: bash run_gemma.sh NAME MODEL TRAIN_TIME}"
TIME="${3:-3:00:00}"
cd "$(dirname "$0")"
mkdir -p logs

submit() { sbatch --parsable "$@"; }

MATH_SFT=$(submit --time="$TIME" sft_lora.sbatch "$NAME" math "$MODEL")
CODE_SFT=$(submit --time="$TIME" sft_lora.sbatch "$NAME" code "$MODEL")
B0_MATH=$(submit --time=2:00:00 quick_eval.sbatch "$MODEL" "runs/$NAME/b0" --n 500 --fewshot 3)
B0_CODE=$(submit --time=2:00:00 code_eval.sbatch "$MODEL" "runs/$NAME/eval-code-b0")
B1_MATH=$(submit --time=2:00:00 --dependency=afterok:"$MATH_SFT" quick_eval.sbatch "runs/$NAME/sft-math/final" "runs/$NAME/b1" --n 500)
B1_CODE=$(submit --time=2:00:00 --dependency=afterok:"$CODE_SFT" code_eval.sbatch "runs/$NAME/sft-code/final" "runs/$NAME/eval-code-b1")

echo "$NAME: sft-math=$MATH_SFT sft-code=$CODE_SFT b0-math=$B0_MATH b0-code=$B0_CODE b1-math=$B1_MATH b1-code=$B1_CODE"
