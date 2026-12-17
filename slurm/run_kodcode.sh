#!/bin/bash
# The whole KodCode pipeline on ICE, chained with job dependencies so it runs unattended:
#   build the split (CPU) -> base-model baselines B0 (2-shot) and SFT for SmolLM2, Gemma E2B, Gemma E4B
#   -> evaluation of each SFT model (B1) on the 500 test problems.
#   hf download KodCode/KodCode-V1 --repo-type dataset --include "data/train-*" --local-dir data/raw/kodcode
#   bash run_kodcode.sh
# Results land in runs/kodcode/<model>-b0 and <model>-b1 (summary.json); SFT models in runs/sft-kodcode
# (SmolLM2, full fine-tune) and runs/gemma-e{2,4}b/sft-kodcode (LoRA).
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
submit() { sbatch --parsable "$@"; }

BUILD=$(submit build_kodcode.sbatch)
after="--dependency=afterok:$BUILD"

B0_S=$(submit $after --time=1:30:00 func_eval.sbatch HuggingFaceTB/SmolLM2-1.7B kodcode runs/kodcode/smollm2-b0 --fewshot 2 --n 500)
B0_2=$(submit $after --time=1:30:00 func_eval.sbatch google/gemma-4-E2B kodcode runs/kodcode/gemma-e2b-b0 --fewshot 2 --n 500)
B0_4=$(submit $after --time=1:30:00 func_eval.sbatch google/gemma-4-E4B kodcode runs/kodcode/gemma-e4b-b0 --fewshot 2 --n 500)

SFT_S=$(submit $after --time=2:00:00 sft.sbatch kodcode)
SFT_2=$(submit $after --time=3:00:00 sft_lora.sbatch gemma-e2b kodcode google/gemma-4-E2B)
SFT_4=$(submit $after --time=4:00:00 sft_lora.sbatch gemma-e4b kodcode google/gemma-4-E4B)

B1_S=$(submit --dependency=afterok:$SFT_S --time=1:30:00 func_eval.sbatch runs/sft-kodcode/final kodcode runs/kodcode/smollm2-b1 --n 500)
B1_2=$(submit --dependency=afterok:$SFT_2 --time=1:30:00 func_eval.sbatch runs/gemma-e2b/sft-kodcode/final kodcode runs/kodcode/gemma-e2b-b1 --n 500)
B1_4=$(submit --dependency=afterok:$SFT_4 --time=1:30:00 func_eval.sbatch runs/gemma-e4b/sft-kodcode/final kodcode runs/kodcode/gemma-e4b-b1 --n 500)

echo "build=$BUILD b0=$B0_S,$B0_2,$B0_4 sft=$SFT_S,$SFT_2,$SFT_4 b1=$B1_S,$B1_2,$B1_4"
