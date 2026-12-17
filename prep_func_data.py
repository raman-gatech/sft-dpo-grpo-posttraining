"""Build small test slices of two function-style code datasets for a headroom check.

Reads random pages of AceCode-87K and KodCode-V1 through the Hugging Face datasets-server
(no download of the full datasets) and writes data/processed/{acecode,kodcode}/test.jsonl.
Run on a machine with internet (the Mac or the ICE login node), then copy the folders to ICE.

    python prep_func_data.py

Nothing is executed here. func_eval.py --reference runs the stored reference programs on ICE and
keeps only problems whose reference passes the runner.

AceCode-87K (TIGER-Lab): LLM-written assert tests; the reference is a stored completion that
passed all of them. KodCode-V1 (KodCode): pytest-style tests and a verified solution; the
Code_Contests, Taco and Codeforces subsets are left out so the slice does not overlap our
CodeContests split, and only easy and medium problems (GPT-4 pass rate based labels) are kept.
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import prompts

API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length={n}"
SKIP_SUBSETS = {"Code_Contests", "Taco", "Codeforces"}


def fetch(ds, offset, n):
    url = API.format(ds=ds, off=offset, n=n)
    last = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                rows = [x["row"] for x in json.load(r)["rows"]]
            time.sleep(1.5)  # stay under the API's rate limit
            return rows
        except urllib.error.HTTPError as e:
            last = e
            wait = int(e.headers.get("Retry-After", 0) or 0) if e.code == 429 else 0
            time.sleep(max(wait, 15 * (attempt + 1)) if e.code == 429 else 3 * (attempt + 1))
        except Exception as e:  # network hiccups: wait and retry
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not fetch {ds} at offset {offset}: {last}")


def acecode(rng, pages, per_page, keep):
    rows, seen = [], set()
    for off in sorted(rng.sample(range(0, 87000), pages)):
        for r in fetch("TIGER-Lab/AceCode-87K", off, per_page):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            passing = [i for i in r["inferences"] if i.get("pass_rate") == 1.0]
            if not passing:
                continue  # no stored program passes all tests: tests may be wrong, skip
            rows.append({
                "id": r["id"],
                "source": r["source"],
                "kind": "assert",
                "prompt": prompts.func_prompt(r["question"]),
                "tests": r["test_cases"],
                "reference": passing[0]["completion"],
            })
    rng.shuffle(rows)
    return rows[:keep]


def kodcode(rng, pages, per_page, keep):
    rows, seen = [], set()
    for off in sorted(rng.sample(range(0, 446000), pages)):
        for r in fetch("KodCode/KodCode-V1", off, per_page):
            if r["question_id"] in seen or r["subset"] in SKIP_SUBSETS:
                continue
            seen.add(r["question_id"])
            if r["gpt_difficulty"] not in ("easy", "medium"):
                continue
            if "from solution import" not in (r["test"] or "") or not r["solution"]:
                continue
            description = r["question"]
            info = r.get("test_info") or []
            if info and info[0].get("function_declaration") and "def " not in description:
                description += "\n\nFunction signature:\n" + info[0]["function_declaration"]
            rows.append({
                "id": r["question_id"],
                "subset": r["subset"],
                "difficulty": r["gpt_difficulty"],
                "kind": "pytest",
                "prompt": prompts.func_prompt(description),
                "tests": r["test"],
                "reference": r["solution"],
            })
    rng.shuffle(rows)
    return rows[:keep]


def write(name, rows, out_dir):
    folder = Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "test.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} problems -> {folder / 'test.jsonl'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--keep", type=int, default=300, help="candidates kept per dataset (before the reference check)")
    p.add_argument("--seed", type=int, default=prompts.SEED)
    args = p.parse_args()
    rng = random.Random(args.seed)
    write("acecode", acecode(rng, pages=40, per_page=20, keep=args.keep), args.out_dir)
    write("kodcode", kodcode(rng, pages=48, per_page=25, keep=args.keep), args.out_dir)


if __name__ == "__main__":
    main()
