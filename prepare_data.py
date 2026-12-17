"""Filter and split OpenR1-Math-220K and CodeContests into the team's shared data files.

Reads the raw files setup_ice.sh downloaded to data/raw/ (or the Hub if they are missing).
On ICE it runs inside sft.sbatch, because it needs more memory than the login node's 4 GB.
Share data/processed/ with the team: SFT, DPO and GRPO all train on train.jsonl and are
all scored on test.jsonl, so the test split must not change once people start using it.

    python prepare_data.py                     # both domains, default sizes
    python prepare_data.py --domains math      # math only
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

import prompts

HUB = {
    "openr1": "hf://datasets/open-r1/OpenR1-Math-220k/data",
    "code_contests": "hf://datasets/deepmind/code_contests/data",
}


def source(args, repo, pattern):
    """Files from the local copy in --raw_dir if there is one, otherwise from the Hub."""
    local = Path(args.raw_dir) / repo / "data"
    if not local.exists():
        return [f"{HUB[repo]}/{pattern}"]
    found = sorted(str(f) for f in local.glob(pattern))
    if not found:
        raise SystemExit(f"{local} has no {pattern}. Download it first (see setup_ice.sh).")
    return found


def load_rows(files):
    builder = "json" if files[0].endswith((".json", ".jsonl")) else "parquet"
    return load_dataset(builder, data_files=files, split="train")


def rank(uid):
    """Deterministic shuffle key, so the split depends only on the seed and the ids."""
    return hashlib.sha256(f"{prompts.SEED}:{uid}".encode()).hexdigest()


def count_tokens(tok, prompt, completion):
    ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
    return len(ids) + 1  # + EOS


def build_math(tok, args):
    files = args.math_files or [
        f for i in range(args.math_shards) for f in source(args, "openr1", f"train-{i:05d}-of-00010.parquet")
    ]
    drops = Counter()
    seen = set()
    rows = []
    for r in load_rows(files):
        answer = (r["answer"] or "").strip()
        if r["question_type"] != "math-word-problem":
            drops["not a word problem (MCQ, proof, other)"] += 1
            continue
        if not answer or answer.lower() == "proof":
            drops["no final answer"] += 1
            continue
        # R1's correctness flags are used only as a filter: if math-verify never matched the
        # reference answer, the answer is probably not checkable. Their text is never kept.
        if not any(r["correctness_math_verify"] or []):
            drops["answer never verified by math-verify"] += 1
            continue
        if r["problem"] in seen:
            drops["duplicate problem"] += 1
            continue
        prompt = prompts.math_prompt(r["problem"])
        completion = prompts.math_completion(r["solution"], answer)
        n = count_tokens(tok, prompt, completion)
        if n > args.math_max_tokens:
            drops[f"longer than {args.math_max_tokens} tokens"] += 1
            continue
        seen.add(r["problem"])
        rows.append({
            "id": r["uuid"],
            "prompt": prompt,
            "completion": completion,
            "answer": answer,
            "n_tokens": n,
            "problem_type": r["problem_type"],
            "source": r["source"],
        })

    rows.sort(key=lambda row: rank(row["id"]))
    n_test = args.math_test
    n_val = args.math_val
    splits = {
        "train": rows[n_test + n_val:],
        "val": rows[n_test:n_test + n_val],
        "test": rows[:n_test],
    }
    return splits, {"files": files, "dropped": dict(drops)}


def build_code_split(ds, split, tok, args, drops):
    rows = []
    for r in ds:
        sols = r["solutions"]
        python = [code for lang, code in zip(sols["language"], sols["solution"]) if lang == prompts.PYTHON3]
        public = r["public_tests"]
        private = r["private_tests"]
        if not public["input"] and not private["input"]:
            drops[f"{split}: no tests"] += 1
            continue
        prompt = prompts.code_prompt(r["description"])

        # Shortest Python 3 solution that fits the length limit
        completion = None
        for code in sorted(python, key=len):
            candidate = prompts.code_completion(code)
            if count_tokens(tok, prompt, candidate) <= args.code_max_tokens:
                completion = candidate
                break
        # Test problems stay even without a usable solution: they are scored by their tests.
        if completion is None and split != "test":
            drops[f"{split}: no Python 3 solution under {args.code_max_tokens} tokens"] += 1
            continue

        if split == "train":
            keep = args.max_train_tests
            public = {k: v[:keep] for k, v in public.items()}
            private = {k: v[:keep] for k, v in private.items()}
        limit = r["time_limit"]
        seconds = limit["seconds"] + limit["nanos"] / 1e9 if limit else None
        rows.append({
            "id": r["name"],
            "prompt": prompt,
            "completion": completion,
            "public_tests": public,
            "private_tests": private,
            "time_limit_s": seconds,
            "memory_limit_bytes": r["memory_limit_bytes"],
            "difficulty": r["difficulty"],
            "cf_rating": r["cf_rating"],
            "source": r["source"],
        })
    return rows


def build_code(tok, args):
    files = {
        "train": args.code_train_files or [
            f for i in range(args.code_shards) for f in source(args, "code_contests", f"train-{i:05d}-of-00039-*.parquet")
        ],
        "val": args.code_valid_files or source(args, "code_contests", "valid-*.parquet"),
        "test": args.code_test_files or source(args, "code_contests", "test-*.parquet"),
    }
    drops = Counter()
    splits = {}
    for split, paths in files.items():
        splits[split] = build_code_split(load_rows(paths), split, tok, args, drops)
    return splits, {"files": files, "dropped": dict(drops)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_domain(out, domain, splits, info, args):
    folder = out / domain
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    hashes = {}
    for split, rows in splits.items():
        path = folder / f"{split}.jsonl"
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(rows)
        hashes[split] = sha256(path)
    ids = {split: [row["id"] for row in rows] for split, rows in splits.items()}
    (folder / "ids.json").write_text(json.dumps(ids, indent=1))
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": prompts.SEED,
        "tokenizer": args.tokenizer,
        "counts": counts,
        "sha256": hashes,
        "args": vars(args),
        **info,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{domain}: {counts}")
    for reason, n in info["dropped"].items():
        print(f"  dropped {n:6d}  {reason}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domains", nargs="+", choices=["math", "code"], default=["math", "code"])
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--raw_dir", default="data/raw", help="local copies from setup_ice.sh")
    p.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--overwrite", action="store_true", help="replace an existing split (tell the team first)")
    p.add_argument("--math_shards", type=int, default=2, help="OpenR1 default-config shards, ~9.4k rows each")
    p.add_argument("--math_files", nargs="+", help="local .jsonl/.parquet files instead of the Hub")
    p.add_argument("--math_test", type=int, default=500)
    p.add_argument("--math_val", type=int, default=200)
    p.add_argument("--math_max_tokens", type=int, default=1024)
    p.add_argument("--code_shards", type=int, default=10, help="CodeContests train shards, ~340 problems each")
    p.add_argument("--code_train_files", nargs="+")
    p.add_argument("--code_valid_files", nargs="+")
    p.add_argument("--code_test_files", nargs="+")
    p.add_argument("--code_max_tokens", type=int, default=2048)
    p.add_argument("--max_train_tests", type=int, default=10, help="tests kept per train problem")
    args = p.parse_args()

    out = Path(args.out_dir)
    for domain in args.domains:
        if (out / domain / "test.jsonl").exists() and not args.overwrite:
            raise SystemExit(f"{out / domain} already has a split. Pass --overwrite only if the team agreed to replace it.")

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if "math" in args.domains:
        splits, info = build_math(tok, args)
        write_domain(out, "math", splits, info, args)
    if "code" in args.domains:
        splits, info = build_code(tok, args)
        write_domain(out, "code", splits, info, args)


if __name__ == "__main__":
    main()
