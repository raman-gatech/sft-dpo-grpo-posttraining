#!/bin/bash
# SFT on the math2 split (Big-Math x NuminaMath) for SmolLM2 (full fine-tune), Gemma E2B and E4B (LoRA), then the
# SFT-model evaluations on the 500 test problems (B1, zero-shot) and the sampled pass@k / GRPO-signal check
# (200 test problems, 16 samples), chained with job dependencies so it runs unattended.
#   bash run_math2_sft.sh              # the base-model baselines (B0) come from run_math2.sh
# Results: runs/math2/<model>-b1/quick_eval/summary.json and runs/mpassk2/<model>-b1/summary.json
# SFT models: runs/sft-math2 (SmolLM2) and runs/gemma-e{2,4}b/sft-math2 (LoRA)
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
submit() { sbatch --parsable "$@"; }

SFT_S=$(submit --time=2:00:00 sft.sbatch math2)
SFT_2=$(submit --time=3:00:00 sft_lora.sbatch gemma-e2b math2 google/gemma-4-E2B)
SFT_4=$(submit --time=4:00:00 sft_lora.sbatch gemma-e4b math2 google/gemma-4-E4B)

dep() { echo "--dependency=afterok:$1"; }
B1_S=$(submit $(dep "$SFT_S") --time=1:30:00 quick_eval.sbatch runs/sft-math2/final runs/math2/smollm2-b1 --domain math2 --n 500)
B1_2=$(submit $(dep "$SFT_2") --time=1:30:00 quick_eval.sbatch runs/gemma-e2b/sft-math2/final runs/math2/gemma-e2b-b1 --domain math2 --n 500)
B1_4=$(submit $(dep "$SFT_4") --time=1:30:00 quick_eval.sbatch runs/gemma-e4b/sft-math2/final runs/math2/gemma-e4b-b1 --domain math2 --n 500)

PK_S=$(submit $(dep "$SFT_S") mpassk.sbatch runs/sft-math2/final runs/mpassk2/smollm2-b1 --domain math2)
PK_2=$(submit $(dep "$SFT_2") mpassk.sbatch runs/gemma-e2b/sft-math2/final runs/mpassk2/gemma-e2b-b1 --domain math2)
PK_4=$(submit $(dep "$SFT_4") mpassk.sbatch runs/gemma-e4b/sft-math2/final runs/mpassk2/gemma-e4b-b1 --domain math2)

echo "sft=$SFT_S,$SFT_2,$SFT_4 b1=$B1_S,$B1_2,$B1_4 passk=$PK_S,$PK_2,$PK_4"
