"""Accuracy on function-style code problems: AceCode-87K and KodCode-V1 slices (prep_func_data.py).

One greedy program per problem, run against the problem's tests (assert lines for AceCode, a
pytest file for KodCode). A basic runner, not a secure sandbox: every program runs as a
subprocess in a temporary folder with time and memory limits. Run it inside an ICE job.

    python func_eval.py --reference --data acecode --out runs/func/x/reference   # runner check
    python func_eval.py --model google/gemma-4-E4B --data kodcode --stop_at_fence \\
        --verified runs/func/x/reference/outputs.jsonl --out runs/func/x
"""
import argparse
import json
import random
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import code_eval
import prompts

MARK = "@@RESULT@@"

# Runs the program once, then every assert on its own, so we know how many pass
HARNESS = f'''
import json, sys
src = open("sol.py").read()
tests = json.load(open("tests.json"))
ns = {{"__name__": "sol"}}
try:
    exec(compile(src, "sol.py", "exec"), ns)
except BaseException:
    print("\\n{MARK}" + json.dumps({{"error": "load"}}))
    sys.exit(0)
passed = 0
for t in tests:
    try:
        exec(t, ns)
        passed += 1
    except BaseException:
        pass
print("\\n{MARK}" + json.dumps({{"passed": passed, "n": len(tests)}}))
'''

# Runs pytest inside the resource-limited child and reports exact per-test pass counts.
PYTEST_HARNESS = f'''
import json, sys, pytest

class _Counter:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
        elif report.failed:
            self.errors += 1

stop_fast = sys.argv[1] == "1"
args = ["-q", "-p", "no:cacheprovider", "--tb=no"]
if stop_fast:
    args.insert(0, "-x")
args.append("test_solution.py")
counter = _Counter()
rc = int(pytest.main(args, plugins=[counter]))
print("\\n{MARK}" + json.dumps({{
    "rc": rc,
    "passed": counter.passed,
    "failed": counter.failed,
    "errors": counter.errors,
    "total": counter.passed + counter.failed + counter.errors,
}}))
sys.exit(0)
'''


def run_assert(code, tests, seconds, max_bytes):
    if not code.strip():
        return "no code", 0
    try:
        compile(code, "sol.py", "exec")
    except (SyntaxError, ValueError):
        return "syntax error", 0
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "sol.py").write_text(code)
        (Path(tmp) / "tests.json").write_text(json.dumps(tests))
        harness_path = Path(tmp) / "harness.py"
        harness_path.write_text(HARNESS)
        try:
            proc = code_eval.run_limited_python(
                harness_path, cwd=tmp, timeout=seconds, max_bytes=max_bytes,
            )
        except subprocess.TimeoutExpired:
            return "timeout", 0
        lines = [l for l in proc.stdout.splitlines() if l.startswith(MARK)]
        if not lines:
            return "runtime error", 0
        info = json.loads(lines[-1][len(MARK):])
        if info.get("error"):
            return "runtime error", 0
        return ("passed" if info["passed"] == info["n"] else "wrong answer"), info["passed"]


def run_pytest_detailed(code, test_src, seconds, max_bytes, stop_fast=False):
    """Run pytest against `code` in a resource-limited child and return (verdict, passed, total).

    Setting stop_fast=False executes all unit tests so partial pass-rate rewards can be computed
    without stopping on the first assertion failure.
    """
    if not code.strip():
        return "no code", 0, 0
    try:
        compile(code, "solution.py", "exec")
    except (SyntaxError, ValueError):
        return "syntax error", 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "solution.py").write_text(code)
        (Path(tmp) / "test_solution.py").write_text(test_src)
        runner_path = Path(tmp) / "_run_pytest.py"
        runner_path.write_text(PYTEST_HARNESS)
        try:
            proc = code_eval.run_limited_python(
                runner_path,
                extra_args=("1" if stop_fast else "0",),
                cwd=tmp,
                timeout=seconds,
                max_bytes=max_bytes,
            )
        except subprocess.TimeoutExpired:
            return "timeout", 0, 0
        lines = [l for l in proc.stdout.splitlines() if l.startswith(MARK)]
        if not lines:
            return "runtime error", 0, 0
        info = json.loads(lines[-1][len(MARK):])
        rc = info["rc"]
        passed = info["passed"]
        total = info["total"]
        if rc == 0:
            return "passed", max(passed, 1), max(total, 1)
        # pytest exit code 1 = test failure; >=2 = import/collection/internal error
        return ("wrong answer" if rc == 1 else "runtime error"), passed, total


def run_pytest(code, test_src, seconds, max_bytes):
    verdict, passed, _ = run_pytest_detailed(code, test_src, seconds, max_bytes, stop_fast=True)
    return verdict, (1 if verdict == "passed" else 0)


def run_sampling(rows, args):
    """Draw args.n_samples programs per problem and report pass@k, GRPO signal, and diversity."""
    programs = code_eval.sample(rows, args)
    unique = {}
    for row, progs in zip(rows, programs):
        for code in progs:
            unique.setdefault((row["id"], code), None)
    by_id = {r["id"]: r for r in rows}
    keys = list(unique)
    print(f"running {len(keys)} distinct programs (of {sum(len(p) for p in programs)} samples)", flush=True)

    def judge_key(key):
        row = by_id[key[0]]
        run = run_assert if row["kind"] == "assert" else run_pytest
        verdict, done = run(key[1], row["tests"], args.max_seconds, args.memory_mb * 2**20)
        return {"id": row["id"], "verdict": verdict, "tests_passed": done, "code": key[1]}

    with ThreadPoolExecutor(args.workers) as pool:
        for key, res in zip(keys, pool.map(judge_key, keys)):
            unique[key] = res

    results, counts, unique_ratios = [], {}, []
    len_pass, len_fail = [], []
    for row, progs in zip(rows, programs):
        counts[row["id"]] = 0
        unique_ratios.append(len(set(progs)) / max(len(progs), 1))
        for s, code in enumerate(progs):
            res = dict(unique[(row["id"], code)], sample=s)
            if res["verdict"] == "passed":
                counts[row["id"]] += 1
                len_pass.append(len(code))
            else:
                len_fail.append(len(code))
            results.append(res)

    ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= args.n_samples]
    values = list(counts.values())
    group = "difficulty" if args.data.startswith("kodcode") else "source"
    by_group = defaultdict(list)
    for row in rows:
        by_group[row[group]].append(counts[row["id"]])

    summary = {
        "model": args.model,
        "data": args.data,
        "split": args.split,
        "n_problems": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "fewshot": args.fewshot,
        **code_eval.curve(values, args.n_samples, ks),
        "solved_at_least_once": sum(c > 0 for c in values),
        "solved_every_time": sum(c == args.n_samples for c in values),
        "grpo_mixed_group_share_g8": (
            code_eval.mixed_group_share(values, args.n_samples, 8) if args.n_samples >= 8 else None
        ),
        "diversity": {
            "mean_unique_program_ratio": round(statistics.mean(unique_ratios), 4) if unique_ratios else None,
            "mean_chars_passed": round(statistics.mean(len_pass), 1) if len_pass else None,
            "mean_chars_failed": round(statistics.mean(len_fail), 1) if len_fail else None,
        },
        f"passk_by_{group}": {
            k: {"n": len(v), **code_eval.curve(v, args.n_samples, ks)}
            for k, v in sorted(by_group.items())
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
    p.add_argument("--reference", action="store_true", help="run the stored reference programs instead")
    p.add_argument("--data", required=True,
                   help="folder under data_dir with test.jsonl: kodcode (the split), kodcode_candidates, acecode_pilot, kodcode_pilot")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--split", default="test", choices=["val", "test"], help="which split of the folder to use (val is for choosing hyperparameters)")
    p.add_argument("--n", type=int, default=200, help="first N problems (after --verified / --shuffle)")
    p.add_argument("--shuffle", action="store_true", help="shuffle problems with prompts.SEED before taking --n")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_seconds", type=float, default=20)
    p.add_argument("--memory_mb", type=int, default=2048)
    p.add_argument("--stop_at_fence", action="store_true")
    p.add_argument("--fewshot", type=int, default=0, help="put this many worked examples (0-2) before each problem")
    p.add_argument("--verified", help="outputs.jsonl from a --reference run: keep only problems whose reference passed")
    p.add_argument("--n_samples", type=int, default=1, help="> 1: sampling mode reporting pass@k, GRPO signal, and diversity")
    p.add_argument("--temperature", type=float, default=0.8, help="sampling mode only")
    p.add_argument("--top_p", type=float, default=0.95, help="sampling mode only")
    p.add_argument("--chunk", type=int, default=16, help="samples per problem per generate call")
    p.add_argument("--out", help="folder for outputs.jsonl and summary.json")
    args = p.parse_args()
    if not args.model and not args.reference:
        p.error("pass --model or --reference")

    rows = code_eval.read_jsonl(Path(args.data_dir) / args.data / f"{args.split}.jsonl")
    if args.verified:
        ok = {r["id"] for r in code_eval.read_jsonl(args.verified) if r["verdict"] == "passed"}
        rows = [r for r in rows if r["id"] in ok]
    if not args.reference:
        if args.shuffle:
            random.Random(prompts.SEED).shuffle(rows)
        rows = rows[:args.n]
        if args.fewshot:
            prefix = prompts.func_fewshot_prefix(args.fewshot)
            rows = [dict(r, prompt=prefix + r["prompt"]) for r in rows]
    if args.n_samples > 1 and not args.reference:
        run_sampling(rows, args)
        return
    programs = [r["reference"] for r in rows] if args.reference else code_eval.generate(rows, args)

    def judge(pair):
        row, code = pair
        run = run_assert if row["kind"] == "assert" else run_pytest
        verdict, done = run(code, row["tests"], args.max_seconds, args.memory_mb * 2**20)
        return {"id": row["id"], "verdict": verdict, "tests_passed": done, "code": code}

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(judge, zip(rows, programs)))

    n = len(results)
    summary = {
        "model": "reference programs" if args.reference else args.model,
        "data": args.data,
        "n": n,
        "accuracy": sum(r["verdict"] == "passed" for r in results) / max(n, 1),
        "verdicts": dict(Counter(r["verdict"] for r in results).most_common()),
    }
    group = "difficulty" if args.data.startswith("kodcode") else "source"
    by = defaultdict(list)
    for row, r in zip(rows, results):
        by[row[group]].append(r["verdict"] == "passed")
    summary[f"accuracy_by_{group}"] = {k: {"n": len(v), "accuracy": sum(v) / len(v)} for k, v in sorted(by.items())}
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
