"""Mine active (mixed-reward, 0 < pass < G) training prompts to eliminate GRPO zero-variance waste.

Supports two fast workflows:
1. Zero-GPU mining from already-generated DPO pairs or sampled rollouts (`--from_dpo_pairs` / `--from_dpo_samples`):
   python mine_active_prompts.py --from_dpo_pairs data/dpo/gemma-e4b-kodcode/train.jsonl --out data/active/e4b_kodcode_ids.json

2. Live GPU mining by drawing G rollouts from pi_SFT on `train.jsonl`:
   python mine_active_prompts.py --domain kodcode --model /tmp/sft --n 5000 --n_samples 8 \\
       --out data/active/e4b_kodcode_ids.json
"""
import argparse
import glob
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import code_eval
import func_eval
import prompts


def select_active_ids_from_counts(pass_counts, n_samples, min_pass=1, max_pass=None):
    """Return sorted active prompt IDs (min_pass <= c <= max_pass) and variance diagnostics."""
    hi = (n_samples - 1) if max_pass is None else max_pass
    active, all_wrong, all_right = [], 0, 0
    for pid, c in sorted(pass_counts.items()):
        if c == 0:
            all_wrong += 1
        elif c >= n_samples:
            all_right += 1
        if min_pass <= c <= hi:
            active.append(pid)
    n = max(len(pass_counts), 1)
    stats = {
        "total_mined": len(pass_counts),
        "n_samples": n_samples,
        "min_pass": min_pass,
        "max_pass": hi,
        "active_count": len(active),
        "active_fraction": round(len(active) / n, 4),
        "all_wrong": all_wrong,
        "all_right": all_right,
    }
    return active, stats


def mine_from_pairs(pairs_path):
    """DPO train pairs already exist only for mixed-reward prompts; extract their unique IDs."""
    rows = code_eval.read_jsonl(pairs_path)
    ids = sorted({r["id"] for r in rows})
    stats = {"source": str(pairs_path), "pair_rows": len(rows), "active_count": len(ids)}
    return ids, stats


def mine_live(args):
    rows = code_eval.read_jsonl(Path(args.data_dir) / args.domain / "train.jsonl")
    random.Random(prompts.SEED).shuffle(rows)
    if args.n:
        rows = rows[:args.n]

    if args.domain == "kodcode":
        args.stop_at_fence = True
        args.max_new_tokens = args.max_new_tokens or 512
        programs = code_eval.sample(rows, args)
        unique = {}
        for row, progs in zip(rows, programs):
            for code in progs:
                unique.setdefault((row["id"], code), None)
        by_id = {r["id"]: r for r in rows}
        keys = list(unique)

        def judge(key):
            row = by_id[key[0]]
            verdict, _ = func_eval.run_pytest(key[1], row["tests"], args.max_seconds, args.memory_mb * 2**20)
            return verdict == "passed"

        with ThreadPoolExecutor(args.workers) as pool:
            for key, ok in zip(keys, pool.map(judge, keys)):
                unique[key] = ok
        counts = {row["id"]: sum(unique[(row["id"], code)] for code in progs) for row, progs in zip(rows, programs)}
    else:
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
        max_new = args.max_new_tokens or 768
        counts = {}
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            inputs = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.n_samples,
                    pad_token_id=tok.pad_token_id,
                )
            texts = tok.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(batch):
                slice_t = texts[j * args.n_samples:(j + 1) * args.n_samples]
                ok_n = 0
                for t in slice_t:
                    try:
                        ok_n += int(bool(verify(parse(f"${r['answer']}$"), parse(prompts.strip_next_problem(t)))))
                    except Exception:
                        pass
                counts[r["id"]] = ok_n
            print(f"mined {len(counts)}/{len(rows)} math prompts", flush=True)

    return select_active_ids_from_counts(counts, args.n_samples, args.min_pass, args.max_pass)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from_dpo_pairs", help="extract mixed-reward IDs directly from a DPO train.jsonl (zero GPU)")
    p.add_argument("--domain", choices=["kodcode", "math2"])
    p.add_argument("--model", help="merged SFT model folder for live mining")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--n", type=int, default=6000, help="number of train prompts to mine")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--min_pass", type=int, default=1)
    p.add_argument("--max_pass", type=int, help="default: n_samples - 1")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max_seconds", type=float, default=20)
    p.add_argument("--memory_mb", type=int, default=2048)
    p.add_argument("--out", required=True, help="output path for active prompt IDs JSON list")
    args = p.parse_args()

    if args.from_dpo_pairs:
        active_ids, stats = mine_from_pairs(args.from_dpo_pairs)
    else:
        if not (args.domain and args.model):
            p.error("pass --from_dpo_pairs, or both --domain and --model")
        active_ids, stats = mine_live(args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(active_ids, indent=1))
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
