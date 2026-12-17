"""Can Big-Math problems get worked solutions from NuminaMath-1.5?

Big-Math-RL-Verified (SynthLabsAI) has a problem, a verifiable answer, a source and a Llama-3.1-8B solve rate,
but no worked solution, and SFT needs one. Most of its problems come from NuminaMath, which does have solutions.
This script matches Big-Math problems back to NuminaMath by problem text and checks that the answers agree.

    hf download SynthLabsAI/Big-Math-RL-Verified --repo-type dataset --local-dir data/raw/bigmath   # gated: accept terms first
    hf download AI-MO/NuminaMath-1.5 --repo-type dataset --include "data/*.parquet" --local-dir data/raw/numina
    python match_bigmath_numina.py --per_source 500 --out runs/bigmath_match
    python match_bigmath_numina.py --selftest      # pipeline check without Big-Math: Numina rows matched to themselves

Matching is exact on lower-cased, whitespace-collapsed text, then on letters and digits only. A match is "usable"
when the answers agree (math-verify), the solution is non-empty, marked valid, and at most --max_chars long.
"""
import argparse
import glob
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def norm(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def loose(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def agree(a, b):
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f"${a}$"), parse(f"${b}$")))
    except Exception:
        return norm(a) == norm(b)


def load_numina(raw_dir):
    cols = ["problem", "solution", "answer", "source", "solution_is_valid", "problem_is_valid"]
    data = {c: [] for c in cols}
    for f in sorted(glob.glob(str(Path(raw_dir) / "data" / "*.parquet"))):
        t = pq.read_table(f, columns=cols).to_pydict()
        for c in cols:
            data[c] += t[c]
    exact, fuzzy = {}, {}
    for i, p in enumerate(data["problem"]):
        exact.setdefault(norm(p), i)
        fuzzy.setdefault(loose(p), i)
    print(f"NuminaMath-1.5: {len(data['problem'])} rows", flush=True)
    return data, exact, fuzzy


def load_bigmath(raw_dir):
    f = sorted(glob.glob(str(Path(raw_dir) / "data" / "*.parquet")))[0]
    t = pq.read_table(f).to_pydict()
    problem_col = "problem" if "problem" in t else next(k for k in t if k not in ("answer", "source", "domain", "llama8b_solve_rate"))
    rows = [{"problem": p, "answer": a, "source": s, "domain": d, "solve_rate": r}
            for p, a, s, d, r in zip(t[problem_col], t["answer"], t["source"], t["domain"], t["llama8b_solve_rate"])]
    print(f"Big-Math: {len(rows)} rows, columns {list(t)}", flush=True)
    print("sources:", Counter(r["source"] for r in rows).most_common(), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bigmath_dir", default="data/raw/bigmath")
    p.add_argument("--numina_dir", default="data/raw/numina")
    p.add_argument("--per_source", type=int, default=500, help="problems sampled from each Big-Math source")
    p.add_argument("--max_chars", type=int, default=3500, help="solution length cap, about 1,000 tokens")
    p.add_argument("--seed", type=int, default=7643)
    p.add_argument("--selftest", action="store_true", help="use Numina rows as the 'Big-Math' input")
    p.add_argument("--out", default="runs/bigmath_match")
    args = p.parse_args()

    data, exact, fuzzy = load_numina(args.numina_dir)
    rng = random.Random(args.seed)
    if args.selftest:
        idx = rng.sample(range(len(data["problem"])), 2000)
        rows = [{"problem": data["problem"][i], "answer": data["answer"][i], "source": data["source"][i],
                 "domain": "", "solve_rate": None} for i in idx]
    else:
        rows = load_bigmath(args.bigmath_dir)

    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    stats = {}
    usable = []
    for source, items in sorted(by_source.items()):
        rng.shuffle(items)
        sample = items[:args.per_source]
        c = Counter()
        for r in sample:
            c["sampled"] += 1
            i = exact.get(norm(r["problem"]))
            kind = "exact"
            if i is None:
                i = fuzzy.get(loose(r["problem"]))
                kind = "loose"
            if i is None:
                continue
            c[f"matched_{kind}"] += 1
            sol = data["solution"][i] or ""
            ok_answer = agree(r["answer"], data["answer"][i])
            c["answer_agrees"] += ok_answer
            has_box = "\\boxed" in sol
            c["solution_has_boxed"] += has_box
            valid = data["solution_is_valid"][i] == "Yes"
            c["solution_valid"] += valid
            if ok_answer and sol.strip() and valid and len(sol) <= args.max_chars:
                c["usable"] += 1
                usable.append({**r, "solution": sol, "numina_source": data["source"][i], "match": kind})
        stats[source] = dict(c)
        n = max(c["sampled"], 1)
        print(f"{source:22s} sampled {c['sampled']:4d} | matched {100 * (c['matched_exact'] + c['matched_loose']) / n:5.1f}% "
              f"(exact {c['matched_exact']}, loose {c['matched_loose']}) | answer agrees {100 * c['answer_agrees'] / n:5.1f}% "
              f"| usable {100 * c['usable'] / n:5.1f}%", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("selftest_summary.json" if args.selftest else "summary.json")).write_text(json.dumps(stats, indent=2))
    if not args.selftest:
        with (out / "usable_sample.jsonl").open("w") as f:
            for r in usable:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(usable)} usable rows saved to {out / 'usable_sample.jsonl'}")


if __name__ == "__main__":
    main()
