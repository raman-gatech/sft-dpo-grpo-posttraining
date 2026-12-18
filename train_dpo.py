"""DPO: train a new LoRA adapter on top of the SFT model with TRL's DPOTrainer.

The SFT model (the shared folder's SFT adapter merged into its base model in memory, see dpo_common.py)
is both the starting policy and, with the new adapter switched off, the frozen reference, so no
ref_model is passed. Pairs come from build_dpo_pairs.py. The LoRA settings, batch size, schedule,
seed and max length default to the ones train_sft.py used, so the methods differ only in the loss.

    S="${SHARED_DIR:-./shared}"
    python train_dpo.py --base google/gemma-4-E2B --sft_adapter "$S/sft/gemma-e2b-math2" --domain math2 \\
        --train_pairs data/dpo/gemma-e2b-math2/train.jsonl --val_pairs data/dpo/gemma-e2b-math2/val.jsonl \\
        --output_dir runs/dpo/gemma-e2b-math2

Saves <output_dir>/adapter (the DPO adapter, ~300 MB). For evaluation, merge SFT + DPO adapters with
merge_dpo.py on node-local disk (dpo_eval.sbatch does this); --save_merged also writes a full merged copy
to <output_dir>/final. Writes run_info.json and log_history.json (rewards/accuracies, rewards/margins, ...).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers
import trl
from datasets import load_dataset
from peft import LoraConfig
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer

import dpo_common
import prompts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dpo_common.add_model_args(p)  # the SFT model: starting policy and frozen reference
    p.add_argument("--domain", required=True, choices=["kodcode", "math2"])
    p.add_argument("--train_pairs", required=True)
    p.add_argument("--val_pairs", help="pairs built from val.jsonl: gives eval loss and reward accuracy")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--beta", type=float, default=0.1, help="0.1 as in the report")
    p.add_argument("--lr", type=float, default=2e-5, help="LoRA DPO: sweep 5e-6, 2e-5, 5e-5 on val")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--batch_size", type=int, default=2, help="pairs per device per step")
    p.add_argument("--grad_accum", type=int, default=16, help="effective batch = batch_size x grad_accum")
    p.add_argument("--max_length", type=int, help="prompt + answer tokens; default = SFT's: 2048 code, 1024 math. "
                                                   "Pairs longer than this are dropped, not cut")
    p.add_argument("--save_steps", type=int, default=0,
                   help="checkpoint every N steps so a timed-out run can resume; 0 = none (runs are short and each checkpoint is 0.6-2 GB)")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, help="default: 2 x lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.0,
                   help="0.0 keeps policy and disabled-adapter reference log-probs aligned at step 0")
    p.add_argument("--lora_targets", help="default: the pattern SFT used for this model family")
    p.add_argument("--max_train_rows", type=int)
    p.add_argument("--max_steps", type=int, default=-1, help="stop early, for smoke tests")
    p.add_argument("--save_merged", action="store_true",
                   help="also save a full merged model (3-16 GB); by default only the small adapter is saved")
    p.add_argument("--no_bf16", action="store_true")
    args = p.parse_args()

    out = Path(args.output_dir)
    files = {"train": args.train_pairs}
    if args.val_pairs:
        files["validation"] = args.val_pairs
    data = load_dataset("json", data_files=files)
    for split in data:
        data[split] = data[split].select_columns(["prompt", "chosen", "rejected"])
    if args.max_train_rows:
        data["train"] = data["train"].select(range(min(args.max_train_rows, len(data["train"]))))

    max_length = args.max_length or (2048 if args.domain == "kodcode" else 1024)
    # Frozen bf16 SFT model, merged in memory from the shared adapter; the new LoRA trains on top
    tok, model = dpo_common.load_sft(args)

    # Drop (never truncate) pairs that do not fit: cutting would remove the boxed answer or closing fence
    def fits(row):
        return all(len(tok(row["prompt"] + row[k], add_special_tokens=False)["input_ids"]) + 1 <= max_length
                   for k in ("chosen", "rejected"))

    dropped = {}
    for split in list(data):
        before = len(data[split])
        data[split] = data[split].filter(fits)
        dropped[split] = before - len(data[split])
    print(f"dropped pairs longer than {max_length} tokens: {dropped}")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_targets or dpo_common.lora_targets(args),
        task_type="CAUSAL_LM",
    )

    config = DPOConfig(
        output_dir=str(out),
        beta=args.beta,
        loss_type="sigmoid",  # the loss in the report (eq. 1)
        disable_dropout=True,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # same as train_sft.py
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=not args.no_bf16,
        max_length=max_length,
        eval_strategy="epoch" if args.val_pairs else "no",
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_total_limit=1,
        logging_steps=5,
        report_to="none",
        seed=prompts.SEED,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # with peft_config, the reference is the model with the adapter switched off
        args=config,
        train_dataset=data["train"],
        eval_dataset=data["validation"] if args.val_pairs else None,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    last = get_last_checkpoint(str(out)) if out.exists() else None
    if last:
        print(f"resuming from {last}")
    start = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    final_eval = trainer.evaluate() if args.val_pairs else {}

    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    if args.save_merged:
        trainer.model.merge_and_unload().save_pretrained(str(out / "final"))
        tok.save_pretrained(str(out / "final"))

    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    info = {
        "args": vars(args),
        "max_length_used": max_length,
        "pairs_dropped_too_long": dropped,
        "train_pairs": len(data["train"]),
        "val_pairs": len(data["validation"]) if args.val_pairs else 0,
        "train_loss": result.training_loss,
        "eval": final_eval,
        "steps": result.global_step,
        "minutes": round((time.time() - start) / 60, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None,
        "device": gpu,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": __import__("peft").__version__},
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
