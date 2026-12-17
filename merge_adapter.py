"""Merge a saved LoRA adapter into its base model and save the merged copy.

train_sft.py does this at the end of a LoRA run. Use this to redo just that step when the save failed (for
example "Disk quota exceeded") after the adapter itself was written:

    python merge_adapter.py --base google/gemma-4-E4B --adapter runs/gemma-e4b/sft-math2/adapter \\
        --out runs/gemma-e4b/sft-math2/final
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="the base model the adapter was trained on")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    print(f"merged {args.adapter} into {args.base} -> {args.out}")


if __name__ == "__main__":
    main()
