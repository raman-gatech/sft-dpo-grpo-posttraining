"""Rough math accuracy for a base model or an SFT checkpoint, scored with math-verify.

A sanity check before handing off a checkpoint, and a quick way to compare base models.
It is not the team's shared evaluation (that one also covers code with pass@1).

    python quick_eval.py --model runs/sft-math/final                   # SFT checkpoint
    python quick_eval.py --model HuggingFaceTB/SmolLM2-1.7B --fewshot 3   # base model
"""
import argparse
import json
import random
from pathlib import Path

import torch
from math_verify import parse, verify
from transformers import AutoModelForCausalLM, AutoTokenizer

import prompts


def verify_math(text, gold_answer):
    """Return True if math-verify confirms the first answer in `text` matches `gold_answer`."""
    clean = prompts.strip_next_problem(text)
    try:
        return bool(verify(parse(f"${gold_answer}$"), parse(clean)))
    except Exception:
        return False


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def sample_pass_k(rows, prefix, tok, model, device, args):
    """args.n_samples answers per problem at args.temperature: pass@k and the GRPO signal share."""
    from code_eval import curve, mixed_group_share

    counts = {}
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        inputs = tok([prefix + r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
        got = [[] for _ in batch]
        left = args.n_samples
        while left > 0:
            m = min(left, args.chunk)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=m,
                    pad_token_id=tok.pad_token_id,
                )
            # sequences come back grouped by prompt: m consecutive ones for each row of the batch
            texts = tok.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for j in range(len(batch)):
                got[j] += texts[j * m:(j + 1) * m]
            left -= m
        for r, texts in zip(batch, got):
            counts[r["id"]] = sum(verify_math(t, r["answer"]) for t in texts)
        print(f"sampled {len(counts)}/{len(rows)} problems", flush=True)

    ks = [k for k in (1, 4, 8, 16, 32) if k <= args.n_samples]
    values = list(counts.values())
    summary = {
        "model": args.model,
        "split": args.split,
        "n_problems": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "fewshot": args.fewshot,
        **curve(values, args.n_samples, ks),
        "solved_at_least_once": sum(c > 0 for c in values),
        "solved_every_time": sum(c == args.n_samples for c in values),
        "grpo_mixed_group_share_g8": mixed_group_share(values, args.n_samples, 8) if args.n_samples >= 8 else None,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "per_problem.json").write_text(json.dumps(counts, indent=1))
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--domain", default="math", help="folder under data_dir: math (OpenR1) or math2 (Big-Math x NuminaMath)")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n", type=int, default=200, help="number of problems")
    p.add_argument("--shuffle", action="store_true", help="shuffle the split (fixed seed) before taking the first N")
    p.add_argument("--fewshot", type=int, default=0, help="solved train examples before each problem (base models)")
    p.add_argument("--max_new_tokens", type=int, default=768)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--out", help="folder for outputs.jsonl and summary.json")
    p.add_argument("--n_samples", type=int, default=1,
                   help="> 1: sampling mode, report pass@k and the share of GRPO groups with a signal (batch_size = problems per call)")
    p.add_argument("--temperature", type=float, default=0.8, help="sampling mode only")
    p.add_argument("--top_p", type=float, default=0.95, help="sampling mode only")
    p.add_argument("--chunk", type=int, default=16, help="samples per problem per generate call")
    args = p.parse_args()

    folder = Path(args.data_dir) / args.domain
    rows = read_jsonl(folder / f"{args.split}.jsonl")
    if args.shuffle:  # math2 lists its sources one after the other; shuffle so --n takes a mixed sample
        random.Random(7643).shuffle(rows)
    rows = rows[:args.n]
    shots = read_jsonl(folder / "train.jsonl")[:args.fewshot]
    prefix = "".join(s["prompt"] + s["completion"] + "\n\n\n" for s in shots)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    if args.n_samples > 1:
        sample_pass_k(rows, prefix, tok, model, device, args)
        return

    results = []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        inputs = tok([prefix + r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            # A few-shot base model tends to keep going with a new problem; keep only its first answer
            text = prompts.strip_next_problem(text)
            correct = verify_math(text, r["answer"])
            results.append({"id": r["id"], "answer": r["answer"], "correct": correct, "output": text})
        print(f"{len(results)}/{len(rows)}  accuracy so far {sum(x['correct'] for x in results) / len(results):.3f}")

    summary = {
        "model": args.model,
        "split": args.split,
        "n": len(results),
        "fewshot": args.fewshot,
        "accuracy": sum(x["correct"] for x in results) / len(results),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "outputs.jsonl").open("w") as f:
            for x in results:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
