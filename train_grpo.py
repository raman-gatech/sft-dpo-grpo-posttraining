"""GRPO / Dr. GRPO / DAPO post-training from a merged SFT model with deterministic verifiers.

The model generates --num_generations rollouts per problem, deterministic verifiers score each
completion, and either a fresh LoRA adapter (--lora_r > 0) or full model weights (--lora_r 0)
learn from group-relative advantages. With LoRA and beta > 0, TRL recovers the frozen reference
policy pi_ref by toggling off the Stage-2 adapter (Merge-Then-New-LoRA, ~50% lower VRAM).

Examples:
    # Phase-1 baseline parity (3k prompts, binary reward, legacy GRPO loss)
    python train_grpo.py --domain math2 --model models/gemma-e4b-math2 --output_dir runs/grpo/gemma-e4b-math2

    # Phase-2 RLVR v2 (DAPO + Clip-Higher + multi-step mu=2 + low KL + fractional code reward)
    python train_grpo.py --domain kodcode --model models/gemma-e4b-kodcode --train_rows 0 \\
        --loss_type dapo --beta 0.0 --num_iterations 2 --epsilon 0.2 --epsilon_high 0.28 \\
        --code_reward_mode fractional --output_dir runs/rlvr_v2/gemma-e4b-kodcode

Every model selects prompts deterministically (fixed seed prompts.SEED) and supports resumable
checkpointing + clean walltime stopping (--max_train_hours).
"""
import argparse
import inspect
import json
import platform
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompts
from func_eval import run_assert, run_pytest, run_pytest_detailed

GEMMA_LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
LLAMA_LORA_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def resolve_lora_targets_from_names(module_names, requested=None):
    """Auto-select LoRA target_modules regex for Gemma multimodal vs. standard Llama/SmolLM models."""
    if requested:
        return requested
    has_lm_prefix = any("language_model." in name for name in module_names)
    return GEMMA_LORA_TARGETS if has_lm_prefix else LLAMA_LORA_TARGETS


def resolve_lora_targets(model, requested=None):
    return resolve_lora_targets_from_names((name for name, _ in model.named_modules()), requested=requested)


def compute_code_reward_score(verdict, passed=0, total=0, mode="binary"):
    """Map execution verdict (and optional test counts) to a scalar reward in [0.0, 1.0].

    - binary: 1.0 if all unit tests pass, else 0.0.
    - fractional: 0.0 for empty/syntax/timeout; 0.1 for valid-syntax runtime error;
                  0.1 + 0.4 * (passed / total) for partial test passes; 1.0 if all pass.
    """
    if mode == "binary":
        return 1.0 if verdict == "passed" else 0.0
    if mode != "fractional":
        raise ValueError(f"Unknown code_reward_mode: {mode}")
    if verdict == "passed":
        return 1.0
    if verdict in ("no code", "syntax error", "timeout"):
        return 0.0
    if total and total > 0:
        frac = max(0.0, min(1.0, passed / total))
        return round(0.1 + 0.4 * frac, 4)
    # Valid syntax, executed, failed at import/runtime before assertions
    return 0.1


def filter_training_rows(
    rows,
    *,
    train_rows=3000,
    seed=prompts.SEED,
    min_solve_rate=None,
    max_solve_rate=None,
    prompt_ids=None,
):
    """Deterministically shuffle and optionally filter training prompts by solve rate or active ID list."""
    selected = list(rows)
    if prompt_ids is not None:
        allowed = set(prompt_ids)
        selected = [r for r in selected if r["id"] in allowed]
    if min_solve_rate is not None or max_solve_rate is not None:
        lo = -1.0 if min_solve_rate is None else min_solve_rate
        hi = 2.0 if max_solve_rate is None else max_solve_rate
        selected = [
            r for r in selected
            if r.get("solve_rate") is not None and lo <= float(r["solve_rate"]) <= hi
        ]
    random.Random(seed).shuffle(selected)
    if train_rows is not None and train_rows > 0:
        selected = selected[:train_rows]
    return selected


class GRPOMetricsTracker:
    """Tracks group-level reward dynamics and zero-variance rates across RLVR rollouts."""

    def __init__(self, group_size=8):
        self.group_size = group_size
        self.total_groups = 0
        self.zero_variance_groups = 0
        self.all_correct_groups = 0
        self.all_wrong_groups = 0
        self.signal_groups = 0
        self.reward_sum = 0.0
        self.reward_count = 0

    def update(self, rewards_flat):
        self.reward_sum += sum(rewards_flat)
        self.reward_count += len(rewards_flat)
        g = self.group_size
        if g <= 0:
            return
        n_groups = len(rewards_flat) // g
        for i in range(n_groups):
            group = rewards_flat[i * g:(i + 1) * g]
            self.total_groups += 1
            lo, hi = min(group), max(group)
            if hi - lo <= 1e-9:
                self.zero_variance_groups += 1
                if lo >= 0.999:
                    self.all_correct_groups += 1
                else:
                    self.all_wrong_groups += 1
            else:
                self.signal_groups += 1

    def summary(self):
        tot = max(1, self.total_groups)
        return {
            "total_groups": self.total_groups,
            "signal_groups": self.signal_groups,
            "zero_variance_groups": self.zero_variance_groups,
            "all_wrong_groups": self.all_wrong_groups,
            "all_correct_groups": self.all_correct_groups,
            "signal_group_fraction": round(self.signal_groups / tot, 4),
            "zero_variance_fraction": round(self.zero_variance_groups / tot, 4),
            "mean_reward": round(self.reward_sum / max(1, self.reward_count), 4),
        }


def _extract_completion_text(comp):
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp and isinstance(comp[0], dict) and "content" in comp[0]:
        return str(comp[0]["content"])
    return str(comp)


def math_reward(completions, answer, log_metric=None, tracker=None, **kwargs):
    """1.0 if math-verify says the answer matches, else 0.0 (same check as quick_eval.py)."""
    from math_verify import parse, verify

    scores = []
    for comp, gold in zip(completions, answer):
        text = prompts.strip_next_problem(_extract_completion_text(comp))
        try:
            ok = bool(verify(parse(f"${gold}$"), parse(text)))
        except Exception:
            ok = False
        scores.append(1.0 if ok else 0.0)
    if tracker is not None:
        tracker.update(scores)
    return scores


def make_code_reward(workers, seconds, memory_mb, mode="binary", tracker=None):
    """Execution-verified code reward (binary pass@1 or fractional unit-test pass rate)."""

    def code_reward(completions, tests, kind, log_metric=None, **kwargs):
        def judge(item):
            comp, test_src, k = item
            code = prompts.extract_code(_extract_completion_text(comp))
            if k == "assert":
                verdict, passed = run_assert(code, test_src, seconds, memory_mb * 2**20)
                total = len(test_src) if isinstance(test_src, list) else 0
                return verdict, passed, total
            if mode == "fractional":
                return run_pytest_detailed(code, test_src, seconds, memory_mb * 2**20, stop_fast=False)
            verdict, passed = run_pytest(code, test_src, seconds, memory_mb * 2**20)
            return verdict, passed, 1

        with ThreadPoolExecutor(workers) as pool:
            outcomes = list(pool.map(judge, zip(completions, tests, kind)))
        verdicts = [v for v, _, _ in outcomes]
        scores = [compute_code_reward_score(v, p, t, mode=mode) for v, p, t in outcomes]
        if tracker is not None:
            tracker.update(scores)
        if log_metric is not None:
            counts = Counter(verdicts)
            for v in ("passed", "syntax error", "runtime error", "timeout", "wrong answer", "no code"):
                log_metric(f"verdict/{v.replace(' ', '_')}", counts[v] / max(len(verdicts), 1))
        return scores

    return code_reward


def main():
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    class WalltimeMonitorCallback(TrainerCallback):
        def __init__(self, tracker_obj, max_hours=0.0):
            self.tracker = tracker_obj
            self.max_seconds = max(0.0, float(max_hours)) * 3600.0
            self.t0 = time.time()

        def on_step_end(self, cb_args, state, control, **kwargs):
            elapsed = time.time() - self.t0
            if self.max_seconds > 0 and elapsed >= self.max_seconds:
                print(
                    f"[walltime] Reached {elapsed / 3600:.2f}h at step {state.global_step}; stopping cleanly.",
                    flush=True,
                )
                control.should_training_stop = True
            return control

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["math2", "kodcode"], required=True)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--model", required=True, help="merged SFT model folder (merge_adapter.py output)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--train_rows", type=int, default=3000,
                   help="random problems from train.jsonl (fixed seed); <=0 uses all rows")
    p.add_argument("--prompt_ids_file", help="optional JSON list of pre-filtered active prompt IDs")
    p.add_argument("--min_solve_rate", type=float, help="math2 difficulty filter: minimum Llama-8B solve_rate")
    p.add_argument("--max_solve_rate", type=float, help="math2 difficulty filter: maximum Llama-8B solve_rate")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=-1, help="stop after this many steps")
    p.add_argument("--max_train_hours", type=float, default=0.0,
                   help="clean walltime stop in hours so saving & evaluation always complete (0 = disabled)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr_scheduler", default="constant_with_warmup")
    p.add_argument("--warmup_steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8, help="answers per forward pass, not problems")
    p.add_argument("--grad_accum", type=int, default=8,
                   help="problems per step = batch_size x grad_accum / num_generations")
    p.add_argument("--generation_batch_size", type=int,
                   help="optional explicit rollout batch size (multiple of num_generations) to saturate GPU VRAM")
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--num_iterations", type=int, default=1,
                   help="inner PPO/GRPO policy steps per rollout batch (mu > 1 activates epsilon clipping)")
    p.add_argument("--beta", type=float, default=0.04, help="KL weight (0.0 disables reference KL)")
    p.add_argument("--epsilon", type=float, default=0.2, help="lower clipping range")
    p.add_argument("--epsilon_high", type=float, help="optional upper clip range for DAPO Clip-Higher (e.g. 0.28)")
    p.add_argument("--loss_type", default="grpo", choices=["grpo", "dr_grpo", "dapo", "bnpo"],
                   help="RLVR loss variant: grpo (v1 baseline), dr_grpo, dapo, or bnpo")
    p.add_argument("--scale_rewards", choices=["group", "batch", "none"],
                   help="optional reward-advantage scaling override (passed if supported by TRL)")
    p.add_argument("--mask_truncated_completions", action="store_true",
                   help="mask completions that hit max_completion_length without EOS (DAPO overlong handling)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_completion_length", type=int, help="default: 768 for math2, 512 for kodcode")
    p.add_argument("--stop_at_fence", action="store_true",
                   help="stop kodcode rollouts at closing ``` fence token (adds ``` token id to eos_token_id)")
    p.add_argument("--code_reward_mode", choices=["binary", "fractional"], default="binary",
                   help="binary (0/1 pass@1) or fractional (partial unit-test pass rate)")
    p.add_argument("--lora_r", type=int, default=64, help="LoRA rank; 0 = full-parameter RL")
    p.add_argument("--lora_alpha", type=int, help="default: 2 x lora_r")
    p.add_argument("--lora_targets", default=None,
                   help="regex for adapter modules (auto-detected for Gemma vs. SmolLM2 if omitted)")
    p.add_argument("--use_vllm", action="store_true", help="accelerate rollouts with TRL's vLLM backend")
    p.add_argument("--vllm_mode", default="colocate", choices=["colocate", "server"])
    p.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.4)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--workers", type=int, default=8, help="code reward: programs tested in parallel")
    p.add_argument("--max_seconds", type=float, default=20, help="code reward: time limit per program")
    p.add_argument("--memory_mb", type=int, default=2048, help="code reward: memory limit per program")
    p.add_argument("--seed", type=int, default=prompts.SEED)
    p.add_argument("--final_dir", help="where to save merged/final model (default: <output_dir>/final)")
    p.add_argument("--no_merge", action="store_true", help="save only the adapter, not a merged model")
    args = p.parse_args()

    out = Path(args.output_dir)
    max_len = args.max_completion_length or (768 if args.domain == "math2" else 512)

    raw_rows = read_jsonl(Path(args.data_dir) / args.domain / "train.jsonl")
    prompt_ids = json.loads(Path(args.prompt_ids_file).read_text()) if args.prompt_ids_file else None
    rows = filter_training_rows(
        raw_rows,
        train_rows=args.train_rows,
        seed=args.seed,
        min_solve_rate=args.min_solve_rate,
        max_solve_rate=args.max_solve_rate,
        prompt_ids=prompt_ids,
    )
    if not rows:
        raise SystemExit("No training rows survived filtering; check --min_solve_rate/--max_solve_rate/--prompt_ids_file")
    keep = ["id", "prompt", "answer"] if args.domain == "math2" else ["id", "prompt", "tests", "kind"]
    data = Dataset.from_list([{k: r[k] for k in keep} for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_ids.json").write_text(json.dumps([r["id"] for r in rows]))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if args.lora_r > 0:
        # Frozen bf16 SFT model; the new LoRA adapter trains in fp32
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        resolved_targets = resolve_lora_targets(model, args.lora_targets)
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha or 2 * args.lora_r,
            lora_dropout=0.0,  # dropout would make policy and reference log-probs disagree at step 0
            target_modules=resolved_targets,
            task_type="CAUSAL_LM",
        )
    else:
        # Full-parameter RLVR: fp32 master weights + bf16 autocast prevents bf16 rounding underflow at small lr
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        resolved_targets = None
        peft_config = None

    tracker = GRPOMetricsTracker(group_size=args.num_generations)
    if args.domain == "math2":
        def reward(completions, answer, log_metric=None, **kwargs):
            return math_reward(completions, answer, log_metric=log_metric, tracker=tracker, **kwargs)
    else:
        reward = make_code_reward(
            args.workers, args.max_seconds, args.memory_mb,
            mode=args.code_reward_mode, tracker=tracker,
        )

    grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    cfg_kwargs = dict(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        num_iterations=args.num_iterations,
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
        seed=args.seed,
    )
    if args.epsilon_high is not None and "epsilon_high" in grpo_params:
        cfg_kwargs["epsilon_high"] = args.epsilon_high
    if args.scale_rewards is not None and "scale_rewards" in grpo_params:
        cfg_kwargs["scale_rewards"] = args.scale_rewards
    if args.mask_truncated_completions and "mask_truncated_completions" in grpo_params:
        cfg_kwargs["mask_truncated_completions"] = True
    if args.generation_batch_size is not None and "generation_batch_size" in grpo_params:
        cfg_kwargs["generation_batch_size"] = args.generation_batch_size
    if args.use_vllm and "use_vllm" in grpo_params:
        cfg_kwargs["use_vllm"] = True
        if "vllm_mode" in grpo_params:
            cfg_kwargs["vllm_mode"] = args.vllm_mode
        if "vllm_gpu_memory_utilization" in grpo_params:
            cfg_kwargs["vllm_gpu_memory_utilization"] = args.vllm_gpu_memory_utilization

    config = GRPOConfig(**cfg_kwargs)
    callbacks = [WalltimeMonitorCallback(tracker, args.max_train_hours)] if args.max_train_hours > 0 else []
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=config,
        train_dataset=data,
        processing_class=tok,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    if args.domain == "kodcode" and args.stop_at_fence:
        fence_ids = tok.encode("```", add_special_tokens=False)
        if len(fence_ids) == 1:
            fid = fence_ids[0]
            base_eos = trainer.generation_config.eos_token_id
            eos_list = list(base_eos) if isinstance(base_eos, (list, tuple)) else ([base_eos] if base_eos is not None else [])
            if fid not in eos_list:
                eos_list.append(fid)
            trainer.generation_config.eos_token_id = eos_list
            if hasattr(trainer, "eos_token_ids") and trainer.eos_token_ids is not None:
                t_eos = list(trainer.eos_token_ids) if isinstance(trainer.eos_token_ids, (list, tuple)) else [trainer.eos_token_ids]
                if fid not in t_eos:
                    t_eos.append(fid)
                trainer.eos_token_ids = t_eos
            print(f"[stop_at_fence] Added closing fence token id {fid} to eos_token_id={eos_list}", flush=True)
    if peft_config is not None:
        trainer.model.print_trainable_parameters()

    last = get_last_checkpoint(str(out))
    start_step = int(last.rsplit("-", 1)[1]) if last else 0
    if last:
        print(f"resuming from {last}", flush=True)
    start = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    minutes = round((time.time() - start) / 60, 1)

    if peft_config is not None:
        trainer.save_model(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        if not args.no_merge:
            final = args.final_dir or str(out / "final")
            trainer.model.merge_and_unload().save_pretrained(final)
            tok.save_pretrained(final)
    else:
        final = args.final_dir or str(out / "final")
        trainer.save_model(final)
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
        "resolved_lora_targets": resolved_targets,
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
        "group_metrics": tracker.summary(),
        "max_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
        "device": gpu,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
        },
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
