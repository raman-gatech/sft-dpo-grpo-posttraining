"""Sanity check for the GRPO rewards: the dataset's own solutions should score about 1, broken ones 0.

    sbatch -p ice-cpu -c 8 --mem 8G -t 0:20:00 -o logs/check-rewards-%j.out --wrap "python check_rewards.py"

(run it with the cs7643 conda environment active, from the code folder)
"""
import random

import prompts
from train_grpo import make_code_reward, math_reward, read_jsonl

N = 64
rng = random.Random(prompts.SEED)

math = rng.sample(read_jsonl("data/processed/math2/train.jsonl"), N)
good = math_reward([r["completion"] for r in math], [r["answer"] for r in math])
bad = math_reward([" The final answer is $\\boxed{-987654321}$." for _ in math], [r["answer"] for r in math])
print(f"math2  reference solutions: {sum(good):.0f}/{N} correct   wrong answers: {sum(bad):.0f}/{N} correct")

code = rng.sample(read_jsonl("data/processed/kodcode/train.jsonl"), N)
reward = make_code_reward(8, 20, 2048)
logged = {}
good = reward([r["completion"] for r in code], [r["tests"] for r in code], [r["kind"] for r in code],
              log_metric=lambda k, v: logged.__setitem__(k, v))
bad = reward(["def nothing():\n    pass\n```" for _ in code], [r["tests"] for r in code], [r["kind"] for r in code])
print(f"kodcode reference solutions: {sum(good):.0f}/{N} correct   stub programs: {sum(bad):.0f}/{N} correct")
print("verdict shares for the reference run:", logged)
