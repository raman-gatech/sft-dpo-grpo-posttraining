"""DPO: sample several answers per problem from the SFT model.

Writes one line per problem to <out>/samples[.shardI].jsonl: {"id", "samples": [text, ...]}.
Resumable (problems already in the file are skipped) and shardable (--shard I --num_shards N,
for a Slurm array). Labeling and pairing happen later on CPU in build_dpo_pairs.py.

    S=/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo
    python sample_for_dpo.py --base google/gemma-4-E4B --sft_adapter $S/sft/gemma-e4b-math2 --domain math2 \
        --out runs/dpo/gemma-e4b-math2/samples

Use --split train for the real pairs and --split val for a small validation set of pairs
(for picking settings). Never use test.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

import code_eval
import dpo_common
import prompts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dpo_common.add_model_args(p)  # the SFT model DPO starts from
    p.add_argument("--domain", required=True, choices=["kodcode", "math2"])
    p.add_argument("--split", default="train", choices=["train", "val"])
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--subset", type=int, help="the shared problem set: shuffle train with prompts.SEED, keep the first SUBSET "
                                              "(3000 for the DPO/GRPO comparison; first id math2 bm_20b10564d01e683c, kodcode Prefill_33738_C)")
    p.add_argument("--n", type=int, help="only the first N problems after --subset (smoke tests; a prefix of the same set)")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, help="default: 512 code, 768 math (same as evaluation)")
    p.add_argument("--batch_size", type=int, default=4, help="problems per generate call")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    args = p.parse_args()
    args.stop_at_fence = args.domain == "kodcode"
    max_new = args.max_new_tokens or (512 if args.domain == "kodcode" else 768)

    rows = code_eval.read_jsonl(Path(args.data_dir) / args.domain / f"{args.split}.jsonl")
    if args.subset:
        random.Random(prompts.SEED).shuffle(rows)
        rows = rows[:args.subset]
        first = {"math2": "bm_20b10564d01e683c", "kodcode": "Prefill_33738_C"}[args.domain]
        if args.split == "train" and args.subset == 3000 and rows[0]["id"] != first:
            raise SystemExit(f"first problem is {rows[0]['id']}, expected {first}: not the shared 3000")
        print(f"shared subset: {len(rows)} problems, first id {rows[0]['id']}", flush=True)
    if args.n:
        rows = rows[:args.n]
    rows = rows[args.shard::args.num_shards]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (f"samples.shard{args.shard}.jsonl" if args.num_shards > 1 else "samples.jsonl")
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} problems in this shard, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    t0 = time.time()
    torch.manual_seed(prompts.SEED + args.shard)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = dpo_common.load_sft(args, device)
    tok.padding_side = "left"
    model.eval()
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    with path.open("a") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            inputs = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_return_sequences=args.n_samples,
                    pad_token_id=tok.pad_token_id,
                    **code_eval.stop_kwargs(args, tok),
                )
            # sequences come back grouped by prompt: n_samples consecutive ones per row
            texts = tok.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(batch):
                f.write(json.dumps({"id": r["id"], "samples": texts[j * args.n_samples:(j + 1) * args.n_samples]},
                                   ensure_ascii=False) + "\n")
            f.flush()
            n_done = i + len(batch)
            took = time.time() - t0
            print(f"sampled {n_done}/{len(todo)}  {took:.0f}s so far, {took / n_done:.1f}s/problem, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else
                  f"sampled {n_done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
