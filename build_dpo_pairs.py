"""DPO: label the sampled answers with the checker and build preference pairs.

For every problem: chosen = a sample that passes, rejected = a sample that fails (both from the SFT
model). Problems where every sample passes or every sample fails give no pair and are skipped.
Writes <out>.jsonl (id, prompt, chosen, rejected) and <out>.stats.json (the counts to report).

    python build_dpo_pairs.py --domain math2 --split train \\
        --samples runs/dpo/gemma-e4b-math2/samples/samples*.jsonl --out data/dpo/gemma-e4b-math2/train
"""
import argparse
import glob
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import code_eval
import prompts
from func_eval import run_pytest


def code_completion(text):
    """Same shape as the SFT completions: the code, then the closing fence."""
    if "```" in text:
        return prompts.code_completion(prompts.extract_code(text))
    return text.rstrip()  # never closed its fence (ran out of tokens)


def math_completion(text):
    """Same shape as the SFT completions: a leading space, then the solution."""
    return " " + text.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, choices=["kodcode", "math2"])
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--samples", required=True, nargs="+", help="samples*.jsonl file(s) or globs from sample_for_dpo.py")
    p.add_argument("--out", required=True, help="path prefix: writes <out>.jsonl and <out>.stats.json")
    p.add_argument("--pairs_per_problem", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max_seconds", type=float, default=20)
    p.add_argument("--memory_mb", type=int, default=2048)
    args = p.parse_args()

    rows = {r["id"]: r for r in code_eval.read_jsonl(Path(args.data_dir) / args.domain / f"{args.split}.jsonl")}
    files = sorted(f for pat in args.samples for f in glob.glob(pat))
    sampled = {}
    for f in files:
        for r in code_eval.read_jsonl(f):
            sampled[r["id"]] = r["samples"]
    unknown = set(sampled) - set(rows)
    if unknown:
        raise SystemExit(f"{len(unknown)} sampled ids are not in {args.split}.jsonl; wrong split?")
    print(f"{len(sampled)} problems with samples from {len(files)} file(s)", flush=True)

    # Label every distinct sample once
    jobs = [(i, text) for i, texts in sampled.items() for text in dict.fromkeys(texts)]
    if args.domain == "kodcode":
        def judge(job):
            i, text = job
            verdict, _ = run_pytest(prompts.extract_code(text), rows[i]["tests"], args.max_seconds, args.memory_mb * 2**20)
            return verdict
        with ThreadPoolExecutor(args.workers) as pool:
            verdicts = list(pool.map(judge, jobs))
    else:
        # math-verify uses signal-based timeouts, which only work on the main thread
        from math_verify import parse, verify
        verdicts = []
        for n, (i, text) in enumerate(jobs):
            ok = verify(parse(f"${rows[i]['answer']}$"), parse(text))
            verdicts.append("passed" if ok else "wrong")
            if n % 5000 == 0:
                print(f"labeled {n}/{len(jobs)}", flush=True)
    verdict_of = {job: v for job, v in zip(jobs, verdicts)}

    rng = random.Random(prompts.SEED)
    make = code_completion if args.domain == "kodcode" else math_completion
    pairs, kinds = [], Counter()
    good_len, bad_len, unfinished = [], [], 0
    n_samples = Counter()
    for i in sorted(sampled):
        uniq = list(dict.fromkeys(sampled[i]))
        n_samples[len(sampled[i])] += 1
        good = [t for t in uniq if verdict_of[(i, t)] == "passed"]
        bad = [t for t in uniq if verdict_of[(i, t)] != "passed"]
        kinds["all_right" if not bad else "all_wrong" if not good else "mixed"] += 1
        if not good or not bad:
            continue
        rng.shuffle(good)
        rng.shuffle(bad)
        for c, r in list(zip(good, bad))[:args.pairs_per_problem]:  # each sample is used in at most one pair
            pairs.append({"id": i, "prompt": rows[i]["prompt"], "chosen": make(c), "rejected": make(r)})
            good_len.append(len(c))
            bad_len.append(len(r))
            if (args.domain == "kodcode" and "```" not in r) or (args.domain == "math2" and "\\boxed" not in r):
                unfinished += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".jsonl").open("w") as f:
        for x in pairs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    n = max(len(sampled), 1)
    stats = {
        "domain": args.domain,
        "split": args.split,
        "problems_sampled": len(sampled),
        "samples_per_problem": dict(n_samples),
        "problems_all_right": kinds["all_right"],
        "problems_all_wrong": kinds["all_wrong"],
        "problems_mixed": kinds["mixed"],
        "mixed_share": kinds["mixed"] / n,
        "pairs": len(pairs),
        "pairs_per_problem": args.pairs_per_problem,
        "sample_pass_rate": sum(v == "passed" for v in verdicts) / max(len(verdicts), 1),
        "verdicts_of_distinct_samples": dict(Counter(verdicts).most_common()),
        # DPO can learn "longer/shorter wins" instead of "correct wins"; check these two
        "mean_chars_chosen": statistics.mean(good_len) if good_len else None,
        "mean_chars_rejected": statistics.mean(bad_len) if bad_len else None,
        "rejected_unfinished_share": unfinished / max(len(pairs), 1),
    }
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
