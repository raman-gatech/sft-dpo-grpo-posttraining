"""Out-of-distribution (OOD) benchmark evaluator for math and code post-training checkpoints.

Evaluates models on standard external benchmarks not drawn from the training generators:
- Math OOD: GSM8K (`openai/gsm8k`, test) and MATH-500 (`HuggingFaceH4/MATH-500`, test)
- Code OOD: HumanEval (`openai/openai_humaneval`, test) and MBPP (`google-research-datasets/mbpp`, sanitized test)

Workflow on offline clusters (e.g., PACE ICE):
    # 1. On the login node (has internet): download and normalize all 4 benchmarks to JSONL
    python ood_eval.py --download_only --ood_dir data/ood

    # 2. On an offline GPU compute node: evaluate any checkpoint
    python ood_eval.py --benchmark math500 --model /tmp/model --ood_dir data/ood --out runs/ood/e4b-grpo/math500
    python ood_eval.py --benchmark humaneval --model /tmp/model --ood_dir data/ood --out runs/ood/e4b-grpo/humaneval
"""
import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import code_eval
import func_eval
import prompts

BENCHMARKS = ("gsm8k", "math500", "humaneval", "mbpp")


def extract_gsm8k_gold(answer_field):
    """Extract the canonical numeric final answer after `####` in GSM8K."""
    if "####" in answer_field:
        return answer_field.split("####", 1)[1].strip().replace(",", "")
    return answer_field.strip()


def extract_mbpp_signature(code):
    """Extract the first `def ...:` line from an MBPP reference solution for unambiguous prompting."""
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") and stripped.endswith(":"):
            return stripped
    return ""


def normalize_humaneval_row(row):
    """Convert a HumanEval row into the unified prompt/test schema."""
    desc = (
        "Complete the following Python 3 function. Return the full function implementation "
        "(including any required imports and the `def` header).\n\n"
        f"{row['prompt'].strip()}"
    )
    return {
        "id": row["task_id"],
        "kind": "humaneval",
        "entry_point": row["entry_point"],
        "stub": row["prompt"],
        "prompt": prompts.func_prompt(desc),
        "tests": row["test"],
    }


def normalize_mbpp_row(row):
    """Convert an MBPP sanitized row into the unified prompt/assert-test schema."""
    desc = (row.get("prompt") or row.get("text") or "").strip()
    sig = extract_mbpp_signature(row.get("code", ""))
    if sig and "def " not in desc:
        desc = f"{desc}\n\nFunction signature:\n{sig}"
    tests = list(row.get("test_list") or [])
    imports = list(row.get("test_imports") or [])
    if imports:
        tests = ["; ".join(imports) + "; " + t for t in tests]
    return {
        "id": f"mbpp_{row['task_id']}",
        "kind": "assert",
        "prompt": prompts.func_prompt(desc),
        "tests": tests,
    }


def run_humaneval(code, stub, test_src, entry_point, seconds, max_bytes):
    """Execute a HumanEval candidate against its `check(candidate)` harness in an isolated child."""
    if not code.strip():
        return "no code"
    # If model omitted the def header and only wrote the body, prepend the HumanEval stub
    candidate_src = code
    if f"def {entry_point}" not in code:
        body = "\n".join("    " + line if line.strip() else "" for line in code.splitlines())
        candidate_src = stub.rstrip() + "\n" + body + "\n"
    try:
        compile(candidate_src, "candidate.py", "exec")
    except (SyntaxError, ValueError):
        return "syntax error"
    full_script = f"{candidate_src}\n\n{test_src}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "run_he.py"
        script_path.write_text(full_script)
        try:
            proc = code_eval.run_limited_python(
                script_path, cwd=tmp, timeout=seconds, max_bytes=max_bytes,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        if proc.returncode == 0:
            return "passed"
        if "AssertionError" in (proc.stderr or ""):
            return "wrong answer"
        return "runtime error"


def download_all(ood_dir):
    """Download and normalize GSM8K, MATH-500, HumanEval, and MBPP to JSONL files."""
    from datasets import load_dataset

    out = Path(ood_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. GSM8K
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = [
        {
            "id": f"gsm8k_{i}",
            "prompt": prompts.math_prompt(r["question"]),
            "answer": extract_gsm8k_gold(r["answer"]),
        }
        for i, r in enumerate(ds)
    ]
    _write_jsonl(out / "gsm8k.jsonl", rows)
    print(f"saved gsm8k: {len(rows)} problems -> {out / 'gsm8k.jsonl'}", flush=True)

    # 2. MATH-500
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [
        {
            "id": r.get("unique_id") or f"math500_{i}",
            "prompt": prompts.math_prompt(r["problem"]),
            "answer": str(r["answer"]).strip(),
            "level": r.get("level"),
            "subject": r.get("subject"),
        }
        for i, r in enumerate(ds)
    ]
    _write_jsonl(out / "math500.jsonl", rows)
    print(f"saved math500: {len(rows)} problems -> {out / 'math500.jsonl'}", flush=True)

    # 3. HumanEval
    ds = load_dataset("openai/openai_humaneval", split="test")
    rows = [normalize_humaneval_row(r) for r in ds]
    _write_jsonl(out / "humaneval.jsonl", rows)
    print(f"saved humaneval: {len(rows)} problems -> {out / 'humaneval.jsonl'}", flush=True)

    # 4. MBPP (sanitized test)
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rows = [normalize_mbpp_row(r) for r in ds]
    _write_jsonl(out / "mbpp.jsonl", rows)
    print(f"saved mbpp: {len(rows)} problems -> {out / 'mbpp.jsonl'}", flush=True)


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def evaluate_math_ood(rows, args):
    import torch
    from math_verify import parse, verify
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    results = []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        inputs = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            clean = prompts.strip_next_problem(text)
            try:
                ok = bool(verify(parse(f"${r['answer']}$"), parse(clean)))
            except Exception:
                ok = False
            results.append({"id": r["id"], "answer": r["answer"], "correct": ok, "output": clean})
        print(
            f"[{args.benchmark}] {len(results)}/{len(rows)} "
            f"acc={sum(x['correct'] for x in results) / len(results):.3f}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "benchmark": args.benchmark,
        "n": len(results),
        "accuracy": sum(x["correct"] for x in results) / max(len(results), 1),
    }
    return summary, results


def evaluate_code_ood(rows, args):
    args.stop_at_fence = True
    if args.fewshot:
        prefix = prompts.func_fewshot_prefix(args.fewshot)
        gen_rows = [dict(r, prompt=prefix + r["prompt"]) for r in rows]
    else:
        gen_rows = rows
    programs = code_eval.generate(gen_rows, args)

    def judge(pair):
        row, code = pair
        if row["kind"] == "humaneval":
            verdict = run_humaneval(
                code, row["stub"], row["tests"], row["entry_point"],
                args.max_seconds, args.memory_mb * 2**20,
            )
        else:
            verdict, _ = func_eval.run_assert(code, row["tests"], args.max_seconds, args.memory_mb * 2**20)
        return {"id": row["id"], "verdict": verdict, "code": code}

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(judge, zip(rows, programs)))

    summary = {
        "model": args.model,
        "benchmark": args.benchmark,
        "n": len(results),
        "accuracy": sum(r["verdict"] == "passed" for r in results) / max(len(results), 1),
        "verdicts": dict(Counter(r["verdict"] for r in results).most_common()),
    }
    return summary, results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download_only", action="store_true", help="download & normalize all 4 OOD benchmarks to --ood_dir")
    p.add_argument("--benchmark", choices=BENCHMARKS, help="which OOD benchmark to evaluate")
    p.add_argument("--model", help="model folder or HF id")
    p.add_argument("--ood_dir", default="data/ood")
    p.add_argument("--n", type=int, help="optional cap on number of problems")
    p.add_argument("--fewshot", type=int, default=0, help="worked code examples for base models (0-2)")
    p.add_argument("--max_new_tokens", type=int, help="default: 768 math, 512 code")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_seconds", type=float, default=15)
    p.add_argument("--memory_mb", type=int, default=2048)
    p.add_argument("--out", help="output directory for summary.json and outputs.jsonl")
    args = p.parse_args()

    if args.download_only:
        download_all(args.ood_dir)
        return
    if not (args.benchmark and args.model):
        p.error("pass --download_only, or both --benchmark and --model")

    path = Path(args.ood_dir) / f"{args.benchmark}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run `python ood_eval.py --download_only --ood_dir {args.ood_dir}` on login node.")
    rows = code_eval.read_jsonl(path)
    if args.n:
        rows = rows[:args.n]

    is_math = args.benchmark in ("gsm8k", "math500")
    args.max_new_tokens = args.max_new_tokens or (768 if is_math else 512)
    summary, results = evaluate_math_ood(rows, args) if is_math else evaluate_code_ood(rows, args)

    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out / "outputs.jsonl", results)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
