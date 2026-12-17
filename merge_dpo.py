"""Merge SFT adapter, then DPO adapter, into the base model, for evaluation. Run on node-local disk.

    python merge_dpo.py --base google/gemma-4-E2B --sft_adapter <shared>/sft/gemma-e2b-math2 \\
        --dpo_adapter runs/dpo/gemma-e2b-math2/adapter --out $TMPDIR/dpo-final
"""
import argparse

from peft import PeftModel

import dpo_common


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dpo_common.add_model_args(p)
    p.add_argument("--dpo_adapter", help="omit to save the SFT model alone (control run)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    tok, model = dpo_common.load_sft(args)
    if args.dpo_adapter:
        model = PeftModel.from_pretrained(model, args.dpo_adapter).merge_and_unload()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"merged {'SFT + DPO adapters' if args.dpo_adapter else 'SFT adapter only'} -> {args.out}")


if __name__ == "__main__":
    main()
