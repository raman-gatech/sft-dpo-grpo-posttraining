"""GRPO from a merged SFT model, with a new LoRA adapter and the checkers as the reward.

The model writes --num_generations answers per problem, the checker scores each one 1 (correct) or 0 (wrong),
and the adapter learns from how each answer did against its group. The merged SFT model, with the adapter
turned off, is the fixed reference for the KL term (TRL does this when it gets peft_config and beta > 0).

    python train_grpo.py --domain math2 --model models/gemma-e4b-math2 --output_dir runs/grpo/gemma-e4b-math2
    python train_grpo.py --domain kodcode --model models/smollm2-lora-kodcode \\
        --lora_targets '.*\\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)' --output_dir runs/grpo/x
    python train_grpo.py ... --max_steps 20      # timing test

Every model trains on the same random --train_rows problems from train.jsonl (fixed seed), so runs compare.
Re-running with the same --output_dir after a timeout resumes from the last checkpoint.
The code reward runs model-written programs, so run this inside a Slurm job.
"""
import argparse
import json
import platform
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import transformers
import trl
from datasets import Dataset
from math_verify import parse, verify
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

import prompts
from func_eval import run_assert, run_pytest
from train_sft import LORA_TARGETS

# Same cut as quick_eval.py: drop anything after the model starts a new problem
NEXT_PROBLEM = "\n\n\nSolve the following"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def math_reward(completions, answer, log_metric=None, **kwargs):
    """1.0 if math-verify says the answer matches, else 0.0 (same check as quick_eval.py)."""
    scores = []
    for text, gold in zip(completions, answer):
        text = text.split(NEXT_PROBLEM)[0]
        try:
            ok = verify(parse(f"${gold}$"), parse(text))
        except Exception:
            ok = False
        scores.append(1.0 if ok else 0.0)
    return scores


def make_code_reward(workers, seconds, memory_mb):
    """1.0 if the program passes all of the problem's tests, else 0.0 (same check as func_eval.py)."""

    def code_reward(completions, tests, kind, log_metric=None, **kwargs):
        def judge(item):
            text, test_src, k = item
            run = run_assert if k == "assert" else run_pytest
            verdict, _ = run(prompts.extract_code(text), test_src, seconds, memory_mb * 2**20)
            return verdict

        with ThreadPoolExecutor(workers) as pool:
            verdicts = list(pool.map(judge, zip(completions, tests, kind)))
        if log_metric is not None:
            counts = Counter(verdicts)
            for v in ("syntax error", "runtime error", "timeout", "wrong answer", "no code"):
                log_metric(f"verdict/{v.replace(' ', '_')}", counts[v] / len(verdicts))
        return [1.0 if v == "passed" else 0.0 for v in verdicts]

    return code_reward


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["math2", "kodcode"], required=True)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--model", required=True, help="merged SFT model folder (merge_adapter.py output)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_rows", type=int, default=3000, help="random problems from train.jsonl (fixed seed)")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many steps (timing tests)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=8, help="answers per forward pass, not problems")
    p.add_argument("--grad_accum", type=int, default=8,
                   help="problems per step = batch_size x grad_accum / num_generations")
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--beta", type=float, default=0.04, help="KL weight (report: 0.04; TRL default 0 turns it off)")
    p.add_argument("--epsilon", type=float, default=0.2, help="clipping range")
    p.add_argument("--loss_type", default="grpo",
                   help="grpo = the GRPO paper's loss, as in the report (TRL's default is dapo)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_completion_length", type=int, help="default: 768 for math2, 512 for kodcode")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, help="default: 2 x lora_r")
    p.add_argument("--lora_targets", default=LORA_TARGETS,
                   help="regex for adapter modules; the default (Gemma) matches nothing in SmolLM2")
    p.add_argument("--save_steps", type=int, default=25)
    p.add_argument("--workers", type=int, default=8, help="code reward: programs tested at once")
    p.add_argument("--max_seconds", type=float, default=20, help="code reward: time limit per program")
    p.add_argument("--memory_mb", type=int, default=2048, help="code reward: memory limit per program")
    p.add_argument("--final_dir", help="where to save SFT model + GRPO adapter merged (default: <output_dir>/final)")
    p.add_argument("--no_merge", action="store_true", help="save only the adapter, not a merged model")
    args = p.parse_args()

    out = Path(args.output_dir)
    max_len = args.max_completion_length or (768 if args.domain == "math2" else 512)

    rows = read_jsonl(Path(args.data_dir) / args.domain / "train.jsonl")
    random.Random(prompts.SEED).shuffle(rows)
    rows = rows[:args.train_rows]
    keep = ["id", "prompt", "answer"] if args.domain == "math2" else ["id", "prompt", "tests", "kind"]
    data = Dataset.from_list([{k: r[k] for k in keep} for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_ids.json").write_text(json.dumps([r["id"] for r in rows]))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Frozen bf16 SFT model; the new adapter trains in fp32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        lora_dropout=0.0,  # dropout would make the policy and reference log-probs disagree for no reason
        target_modules=args.lora_targets,
        task_type="CAUSAL_LM",
    )

    if args.domain == "math2":
        reward = math_reward
    else:
        reward = make_code_reward(args.workers, args.max_seconds, args.memory_mb)

    config = GRPOConfig(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=max_len,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        epsilon=args.epsilon,
        loss_type=args.loss_type,
        disable_dropout=True,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=prompts.SEED,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=config,
        train_dataset=data,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    last = get_last_checkpoint(str(out))
    start_step = int(last.rsplit("-", 1)[1]) if last else 0
    if last:
        print(f"resuming from {last}")
    start = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    minutes = round((time.time() - start) / 60, 1)

    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    if not args.no_merge:
        # Merged copy (SFT model + GRPO adapter): what the evaluation scripts load
        final = args.final_dir or str(out / "final")
        trainer.model.merge_and_unload().save_pretrained(final)
        tok.save_pretrained(final)

    logs = [x for x in trainer.state.log_history if "reward" in x]
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))

    def mean(key, part):
        vals = [x[key] for x in part if key in x]
        return round(sum(vals) / len(vals), 4) if vals else None

    first, last20 = logs[:20], logs[-20:]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    info = {
        "args": vars(args),
        "max_completion_length": max_len,
        "train_rows": len(data),
        "steps": result.global_step,
        "minutes_this_job": minutes,
        "seconds_per_step_this_job": round(minutes * 60 / max(result.global_step - start_step, 1), 1),
        "reward_first_20_steps": mean("reward", first),
        "reward_last_20_steps": mean("reward", last20),
        "frac_reward_zero_std_first_20": mean("frac_reward_zero_std", first),
        "frac_reward_zero_std_last_20": mean("frac_reward_zero_std", last20),
        "kl_last_20": mean("kl", last20),
        "max_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
        "device": gpu,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": __import__("peft").__version__,
        },
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
