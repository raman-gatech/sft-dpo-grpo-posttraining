"""pass@1 on CodeContests: write one program per problem, run it on the problem's tests.

A basic runner for the milestone baselines, not a secure sandbox: each program runs as a
subprocess in a temporary folder with time and memory limits. Run it inside an ICE job.
Outputs are compared token by token (whitespace-insensitive), so problems that accept
several correct answers, or need float tolerance, can be marked wrong.

    python code_eval.py --model runs/sft-code/final --out runs/eval-code/b1
    python code_eval.py --model HuggingFaceTB/SmolLM2-1.7B --out runs/eval-code/b0
    python code_eval.py --reference --split val    # check the runner on the dataset's own solutions

Sampling mode (--n_samples > 1): draw N programs per problem at a temperature and report
pass@k with the unbiased estimator of Chen et al. 2021, instead of one greedy program:

    python code_eval.py --model runs/sft-code/final --n_samples 32 --temperature 0.8 \\
        --batch_size 2 --stop_at_fence --verified runs/eval-code/b1/reference/outputs.jsonl \\
        --only_verified --out runs/passk/smollm2-b1
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import prompts


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


# Child-side resource guard run AFTER exec (avoids thread-unsafe preexec_fn fork deadlocks
# when invoked from ThreadPoolExecutor inside a multi-threaded PyTorch/CUDA process).
_RLIMIT_BOOTSTRAP = """
import math, resource, runpy, sys
max_bytes = int(sys.argv[1])
cpu_secs = int(sys.argv[2])
target = sys.argv[3]
sys.argv = [target] + sys.argv[4:]
for lim, val in (
    (getattr(resource, "RLIMIT_AS", None), (max_bytes, max_bytes)),
    (getattr(resource, "RLIMIT_CPU", None), (cpu_secs, cpu_secs)),
    (getattr(resource, "RLIMIT_FSIZE", None), (64 * 1024 * 1024, 64 * 1024 * 1024)),
):
    if lim is not None:
        try:
            soft, hard = resource.getrlimit(lim)
            if hard != resource.RLIM_INFINITY:
                val = (min(val[0], hard), min(val[1], hard))
            resource.setrlimit(lim, val)
        except (ValueError, OSError):
            pass
runpy.run_path(target, run_name="__main__")
""".strip()


def run_limited_python(script_path, extra_args=(), *, cwd, timeout, max_bytes, stdin_data=None):
    """Run a Python script in a new process group with child-side resource limits (no preexec_fn).

    Using start_new_session=True without preexec_fn lets Python use posix_spawn (safe under
    multi-threaded PyTorch/CUDA) and guarantees timeouts kill the entire process group.
    """
    cpu_secs = max(1, math.ceil(timeout) + 1)
    cmd = [
        sys.executable, "-I", "-c", _RLIMIT_BOOTSTRAP,
        str(int(max_bytes)), str(cpu_secs), str(script_path), *map(str, extra_args),
    ]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def run_program(code, tests, seconds, max_bytes):
    """Run code on each (input, expected) pair, stopping at the first failure."""
    if not code.strip():
        return "no code", 0
    try:
        compile(code, "main.py", "exec")
    except (SyntaxError, ValueError):
        return "syntax error", 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(code)
        for i, (given, expected) in enumerate(tests):
            try:
                proc = run_limited_python(
                    path, cwd=tmp, timeout=seconds, max_bytes=max_bytes, stdin_data=given,
                )
            except subprocess.TimeoutExpired:
                return "timeout", i
            if proc.returncode != 0:
                return "runtime error", i
            if proc.stdout.split() != expected.split():
                return "wrong answer", i
    return "passed", len(tests)


def tests_of(row):
    """Public tests first, then private ones."""
    pairs = []
    for key in ("public_tests", "private_tests"):
        pairs += list(zip(row[key]["input"], row[key]["output"]))
    return pairs


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    return tok, model, device


def stop_kwargs(args, tok):
    """Stop each sequence at the closing code fence: extract_code drops everything after it anyway."""
    if getattr(args, "stop_at_fence", False):
        return {"stop_strings": ["```"], "tokenizer": tok}
    return {}


def generate(rows, args):
    import torch

    tok, model, device = load_model(args)
    programs = []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        inputs = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                **stop_kwargs(args, tok),
            )
        texts = tok.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        programs += [prompts.extract_code(text) for text in texts]
        print(f"generated {len(programs)}/{len(rows)}")
    return programs


def sample(rows, args):
    """args.n_samples programs per row, drawn at args.temperature. Returns one list per row."""
    import torch

    tok, model, device = load_model(args)
    programs = []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        inputs = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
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
                    **stop_kwargs(args, tok),
                )
            # sequences come back grouped by prompt: m consecutive ones for each row of the batch
            texts = tok.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for j in range(len(batch)):
                got[j] += [prompts.extract_code(t) for t in texts[j * m:(j + 1) * m]]
            left -= m
        programs += got
        print(f"sampled {len(programs)}/{len(rows)} problems", flush=True)
    return programs


def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples of which c are correct (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    p = 1.0
    for i in range(n - c + 1, n + 1):
        p *= 1 - k / i
    return 1 - p


def mixed_group_share(counts, n, g=8):
    """Share of GRPO groups that carry a learning signal.

    A group is g samples for one problem. GRPO learns nothing from a group where every sample
    is right or every sample is wrong. counts = correct samples per problem out of n; the groups
    are drawn without replacement, and the answer is averaged over problems.
    """
    from math import comb

    total = 0.0
    for c in counts:
        total += 1 - comb(n - c, g) / comb(n, g) - comb(c, g) / comb(n, g)
    return total / max(len(counts), 1)


def curve(counts, n, ks):
    """Mean pass@k over problems; counts = number of correct samples per problem."""
    return {f"pass@{k}": sum(pass_at_k(n, c, k) for c in counts) / max(len(counts), 1) for k in ks if k <= n}


def run_sampling(rows, args, judge_one):
    programs = sample(rows, args)
    # Identical programs for the same problem get one verdict: base models repeat themselves a lot
    unique = {}
    for row, progs in zip(rows, programs):
        for code in progs:
            unique.setdefault((row["id"], code), None)
    by_id = {r["id"]: r for r in rows}
    keys = list(unique)
    print(f"running {len(keys)} distinct programs (of {sum(len(p) for p in programs)} samples)", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for key, res in zip(keys, pool.map(lambda k: judge_one(by_id[k[0]], k[1]), keys)):
            unique[key] = res

    results, counts = [], {}
    for row, progs in zip(rows, programs):
        counts[row["id"]] = 0
        for s, code in enumerate(progs):
            res = dict(unique[(row["id"], code)], sample=s)
            counts[row["id"]] += res["verdict"] == "passed"
            results.append(res)

    ks = [k for k in (1, 4, 8, 16, 32, 64) if k <= args.n_samples]
    easy = [r["id"] for r in rows if (r.get("cf_rating") or 99999) <= args.easy_rating]
    summary = {
        "model": args.model,
        "split": args.split,
        "n_problems": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        **curve(list(counts.values()), args.n_samples, ks),
        "solved_at_least_once": sum(c > 0 for c in counts.values()),
        "grpo_mixed_group_share_g8": mixed_group_share(list(counts.values()), args.n_samples, 8) if args.n_samples >= 8 else None,
        f"easy_cf<={args.easy_rating}": {
            "n_problems": len(easy),
            **curve([counts[i] for i in easy], args.n_samples, ks),
            "solved_at_least_once": sum(counts[i] > 0 for i in easy),
        },
        "verdicts": dict(Counter(r["verdict"] for r in results).most_common()),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "outputs.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / "per_problem.json").write_text(json.dumps(counts, indent=1))
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="model to evaluate")
    p.add_argument("--reference", action="store_true", help="run the dataset's reference solutions instead")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n", type=int, help="first N problems only")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--workers", type=int, default=8, help="programs run in parallel")
    p.add_argument("--max_seconds", type=float, default=10, help="cap on the per-test time limit")
    p.add_argument("--memory_mb", type=int, default=2048)
    p.add_argument("--verified", help="outputs.jsonl from a --reference run: also score only the problems it passed")
    p.add_argument("--only_verified", action="store_true", help="with --verified: generate for the verified problems only")
    p.add_argument("--out", help="folder for outputs.jsonl and summary.json")
    p.add_argument("--n_samples", type=int, default=1, help="> 1: sampling mode, report pass@k (batch_size = problems per call)")
    p.add_argument("--temperature", type=float, default=0.8, help="sampling mode only")
    p.add_argument("--top_p", type=float, default=0.95, help="sampling mode only")
    p.add_argument("--chunk", type=int, default=32, help="samples per problem per generate call")
    p.add_argument("--easy_rating", type=int, default=1200, help="also report pass@k on problems rated at most this")
    p.add_argument("--stop_at_fence", action="store_true", help="stop generating at the closing ``` (same program, faster)")
    args = p.parse_args()
    if not args.model and not args.reference:
        p.error("pass --model or --reference")

    rows = read_jsonl(Path(args.data_dir) / "code" / f"{args.split}.jsonl")[:args.n]
    if args.only_verified:
        ok = {r["id"] for r in read_jsonl(args.verified) if r["verdict"] == "passed"}
        rows = [r for r in rows if r["id"] in ok]

    def judge_one(row, code):
        tests = tests_of(row)
        # Python is slower than the C++ the limits were set for: allow 2x, between 2 s and the cap
        seconds = min(args.max_seconds, max(2.0, 2 * (row["time_limit_s"] or 1)))
        verdict, done = run_program(code, tests, seconds, args.memory_mb * 2**20)
        public = len(row["public_tests"]["input"])
        return {
            "id": row["id"],
            "verdict": verdict,
            "tests_passed": done,
            "n_tests": len(tests),
            "passed_public": done >= public and public > 0,
            "code": code,
        }

    if args.n_samples > 1 and not args.reference:
        run_sampling(rows, args, judge_one)
        return

    if args.reference:
        rows = [r for r in rows if r["completion"]]
        programs = [prompts.extract_code(r["completion"]) for r in rows]
    else:
        programs = generate(rows, args)

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda pair: judge_one(*pair), zip(rows, programs)))

    n = len(results)
    summary = {
        "model": "reference solutions" if args.reference else args.model,
        "split": args.split,
        "n": n,
        "pass@1": sum(r["verdict"] == "passed" for r in results) / n,
        "passed_public_tests": sum(r["passed_public"] for r in results) / n,
        "verdicts": dict(Counter(r["verdict"] for r in results).most_common()),
    }
    # Problems whose reference solution passes this runner, so a correct program can't be marked wrong
    # because of multiple valid answers, interactive judging or float tolerance
    if args.verified:
        ok = {r["id"] for r in read_jsonl(args.verified) if r["verdict"] == "passed"}
        subset = [r for r in results if r["id"] in ok]
        summary["verified_n"] = len(subset)
        summary["pass@1_verified"] = sum(r["verdict"] == "passed" for r in subset) / max(len(subset), 1)
    print(json.dumps(summary, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "outputs.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
