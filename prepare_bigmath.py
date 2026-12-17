"""Build the second math split ('math2') from Big-Math problems and NuminaMath solutions.

Big-Math-RL-Verified (SynthLabsAI, Apache-2.0) has checkable answers and a Llama-3.1-8B solve rate but no worked
solutions. Its orca_math and cn_k12 problems are also in NuminaMath-1.5, which has solutions, so each problem is
matched back by text (match_bigmath_numina.py showed 97.6% and 93.2% usable). Files in the same format as the
OpenR1 split: id, prompt, completion, answer, n_tokens, source, plus the Big-Math solve rate for later GRPO filtering.

    python prepare_bigmath.py          # needs data/raw/bigmath and data/raw/numina (see match_bigmath_numina.py)

A problem is kept when its Numina solution is valid, its Numina answer agrees with Big-Math's (math-verify),
and prompt + solution fit in --max_tokens. Test and validation take the same number of problems from each source;
train takes up to --max_train_per_source from each. The split depends only on the seed and the problem text.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import match_bigmath_numina as m
import prompts


def rank(text):
    return hashlib.sha256(f"{prompts.SEED}:{m.norm(text)}".encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bigmath_dir", default="data/raw/bigmath")
    p.add_argument("--numina_dir", default="data/raw/numina")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--name", default="math2")
    p.add_argument("--sources", nargs="+", default=["orca_math", "cn_k12"])
    p.add_argument("--n_test", type=int, default=500, help="total, split evenly across sources")
    p.add_argument("--n_val", type=int, default=200, help="total, split evenly across sources")
    p.add_argument("--max_train_per_source", type=int, default=5000)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-1.7B")
    args = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    data, exact, fuzzy = m.load_numina(args.numina_dir)
    rows = [r for r in m.load_bigmath(args.bigmath_dir) if r["source"] in args.sources]
    per = len(args.sources)
    need = args.n_test // per + args.n_val // per + args.max_train_per_source

    splits = {"test": [], "val": [], "train": []}
    drops = Counter()
    seen = set()
    for source in args.sources:
        items = sorted((r for r in rows if r["source"] == source), key=lambda r: rank(r["problem"]))
        kept = 0
        for r in items:
            if kept >= need:
                break
            key = m.norm(r["problem"])
            if key in seen:
                drops[f"{source}: duplicate problem"] += 1
                continue
            i = exact.get(key)
            if i is None:
                i = fuzzy.get(m.loose(r["problem"]))
            if i is None:
                drops[f"{source}: no NuminaMath match"] += 1
                continue
            solution = data["solution"][i] or ""
            if data["solution_is_valid"][i] != "Yes" or not solution.strip():
                drops[f"{source}: no valid solution"] += 1
                continue
            if not m.agree(r["answer"], data["answer"][i]):
                drops[f"{source}: answers disagree"] += 1
                continue
            answer = r["answer"].strip()
            prompt = prompts.math_prompt(r["problem"])
            completion = prompts.math_completion(solution, answer)
            n_tokens = len(tok(prompt + completion, add_special_tokens=False)["input_ids"]) + 1
            if n_tokens > args.max_tokens:
                drops[f"{source}: longer than {args.max_tokens} tokens"] += 1
                continue
            seen.add(key)
            row = {
                "id": "bm_" + hashlib.sha256(key.encode()).hexdigest()[:16],
                "prompt": prompt,
                "completion": completion,
                "answer": answer,
                "n_tokens": n_tokens,
                "source": source,
                "solve_rate": r["solve_rate"],
            }
            k = args.n_test // per
            v = args.n_val // per
            name = "test" if sum(x["source"] == source for x in splits["test"]) < k else (
                "val" if sum(x["source"] == source for x in splits["val"]) < v else "train")
            splits[name].append(row)
            kept += 1
        print(f"{source}: kept {kept}", flush=True)

    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": prompts.SEED, "sources": args.sources, "max_tokens": args.max_tokens,
                "dropped": dict(drops), "splits": {}}
    for name, part in splits.items():
        path = out / f"{name}.jsonl"
        with path.open("w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rates = [r["solve_rate"] for r in part if r["solve_rate"] is not None]
        manifest["splits"][name] = {
            "n": len(part),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "by_source": dict(Counter(r["source"] for r in part)),
            "mean_llama8b_solve_rate": round(sum(rates) / max(len(rates), 1), 3),
        }
        print(name, manifest["splits"][name], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("dropped:", dict(drops))


if __name__ == "__main__":
    main()
