"""Build the KodCode-V1 code split: sample candidates, check their reference solutions, then split.

KodCode-V1 (KodCode/KodCode-V1, CC-BY-NC-4.0) has 447K Python questions, each with a solution and
pytest-style tests that the authors ran against each other. Download it once on the login node:

    hf download KodCode/KodCode-V1 --repo-type dataset --include "data/train-*" --local-dir data/raw/kodcode

Then (build_kodcode.sbatch runs all three steps in one CPU job):

    python prepare_kodcode.py candidates
    python func_eval.py --reference --data kodcode_candidates --workers 16 --out runs/kodcode/reference
    python prepare_kodcode.py split --verified runs/kodcode/reference/outputs.jsonl

Candidates are a random sample of problems from every subset except Code_Contests, Taco and Codeforces
(those overlap the CodeContests data we already evaluated), all three GPT-4 difficulty labels, short
enough for 1,024 tokens. Only problems whose reference solution passes OUR runner survive, so a correct
program is never scored wrong. Output: data/processed/kodcode/{train,val,test}.jsonl and manifest.json,
every row with id, subset, difficulty, kind, prompt, completion, tests, reference (tests and reference
are what a GRPO reward needs).
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import prompts

SKIP_SUBSETS = {"Code_Contests", "Taco", "Codeforces"}
COLUMNS = ["question_id", "subset", "style", "question", "solution", "test", "test_info", "gpt_difficulty"]


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def eligible(r, max_chars):
    return (
        r["subset"] not in SKIP_SUBSETS
        and r["gpt_difficulty"] in ("easy", "medium", "hard")
        and r["question"] and r["solution"] and r["test"]
        and "from solution import" in r["test"]
        and len(r["question"]) + len(r["solution"]) <= max_chars
    )


def make_prompt(r):
    description = r["question"]
    info = r.get("test_info") or []
    if info and info[0].get("function_declaration") and "def " not in description:
        description += "\n\nFunction signature:\n" + info[0]["function_declaration"]
    return prompts.func_prompt(description)


def candidates(args):
    import pyarrow.parquet as pq

    rows, seen = [], set()
    shards = sorted(Path(args.raw_dir, "data").glob("train-*.parquet"))[:args.max_shards]
    if not shards:
        raise SystemExit(f"no parquet shards in {args.raw_dir}/data; see the download command in the docstring")
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=4000, columns=COLUMNS):
            for r in batch.to_pylist():
                if not eligible(r, args.max_chars):
                    continue
                key = hashlib.md5(normalize(r["question"]).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(r)
        print(f"{shard.name}: {len(rows)} eligible so far", flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[:args.pool]
    out = Path(args.out_dir) / "kodcode_candidates"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["question_id"],
                "subset": r["subset"],
                "difficulty": r["gpt_difficulty"],
                "kind": "pytest",
                "prompt": make_prompt(r),
                "tests": r["test"],
                "reference": r["solution"],
            }, ensure_ascii=False) + "\n")
    print(f"kept {len(rows)} candidates -> {out / 'test.jsonl'}")
    print("subsets:", Counter(r["subset"] for r in rows).most_common())
    print("difficulty:", Counter(r["gpt_difficulty"] for r in rows).most_common())


def split(args):
    cand = [json.loads(l) for l in open(Path(args.out_dir) / "kodcode_candidates" / "test.jsonl")]
    ok = {json.loads(l)["id"] for l in open(args.verified) if json.loads(l)["verdict"] == "passed"}
    rows = [r for r in cand if r["id"] in ok]
    print(f"{len(rows)} of {len(cand)} candidates have a reference that passes the runner")
    random.Random(args.seed).shuffle(rows)
    for r in rows:
        r["completion"] = prompts.code_completion(r["reference"])
    parts = {"test": rows[:args.n_test], "val": rows[args.n_test:args.n_test + args.n_val],
             "train": rows[args.n_test + args.n_val:]}
    out = Path(args.out_dir) / "kodcode"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "KodCode/KodCode-V1 (CC-BY-NC-4.0)", "seed": args.seed,
                "skipped_subsets": sorted(SKIP_SUBSETS), "splits": {}}
    for name, part in parts.items():
        path = out / f"{name}.jsonl"
        with path.open("w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][name] = {
            "n": len(part),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "difficulty": dict(Counter(r["difficulty"] for r in part)),
            "subsets": dict(Counter(r["subset"] for r in part)),
        }
        print(name, len(part), dict(Counter(r["difficulty"] for r in part)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["candidates", "split"])
    p.add_argument("--raw_dir", default="data/raw/kodcode")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--pool", type=int, default=13000, help="candidates to sample (before the reference check)")
    p.add_argument("--max_chars", type=int, default=3500, help="question + solution length cap (about 1,000 tokens)")
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--n_val", type=int, default=200)
    p.add_argument("--verified", help="outputs.jsonl of func_eval.py --reference on the candidates (split stage)")
    p.add_argument("--max_shards", type=int, help="read only the first N parquet shards (smoke tests)")
    p.add_argument("--seed", type=int, default=prompts.SEED)
    args = p.parse_args()
    if args.stage == "candidates":
        candidates(args)
    else:
        if not args.verified:
            p.error("split needs --verified")
        split(args)


if __name__ == "__main__":
    main()
