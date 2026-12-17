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
import subprocess
import sys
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
        (Path(tmp) / "harness.py").write_text(HARNESS)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "harness.py"],
                capture_output=True, text=True, timeout=seconds, cwd=tmp,
                stdin=subprocess.DEVNULL, preexec_fn=code_eval.limit_memory(max_bytes),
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


def run_pytest(code, test_src, seconds, max_bytes):
    if not code.strip():
        return "no code", 0
    try:
        compile(code, "solution.py", "exec")
    except (SyntaxError, ValueError):
        return "syntax error", 0
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "solution.py").write_text(code)
        (Path(tmp) / "test_solution.py").write_text(test_src)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "test_solution.py"],
                capture_output=True, text=True, timeout=seconds, cwd=tmp,
                stdin=subprocess.DEVNULL, preexec_fn=code_eval.limit_memory(max_bytes),
            )
        except subprocess.TimeoutExpired:
            return "timeout", 0
        if proc.returncode == 0:
            return "passed", 1
        # 1 = a test failed; anything else = import error, no tests collected, interrupted
        return ("wrong answer" if proc.returncode == 1 else "runtime error"), 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="model to evaluate")
    p.add_argument("--reference", action="store_true", help="run the stored reference programs instead")
    p.add_argument("--data", required=True,
                   help="folder under data_dir with test.jsonl: kodcode (the split), kodcode_candidates, acecode_pilot, kodcode_pilot")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--split", default="test", choices=["val", "test"], help="which split of the folder to use (val is for choosing hyperparameters)")
    p.add_argument("--n", type=int, default=200, help="first N problems (after the --verified filter)")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_seconds", type=float, default=20)
    p.add_argument("--memory_mb", type=int, default=2048)
    p.add_argument("--stop_at_fence", action="store_true")
    p.add_argument("--fewshot", type=int, default=0, help="put this many worked examples (0-2) before each problem")
    p.add_argument("--verified", help="outputs.jsonl from a --reference run: keep only problems whose reference passed")
    p.add_argument("--out", help="folder for outputs.jsonl and summary.json")
    args = p.parse_args()
    if not args.model and not args.reference:
        p.error("pass --model or --reference")

    rows = code_eval.read_jsonl(Path(args.data_dir) / args.data / f"{args.split}.jsonl")
    if args.verified:
        ok = {r["id"] for r in code_eval.read_jsonl(args.verified) if r["verdict"] == "passed"}
        rows = [r for r in rows if r["id"] in ok]
    if not args.reference:
        rows = rows[:args.n]
        if args.fewshot:
            prefix = prompts.func_fewshot_prefix(args.fewshot)
            rows = [dict(r, prompt=prefix + r["prompt"]) for r in rows]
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
