"""SFT baseline (B1): fine-tune the base model on verified-correct solutions.

The saved model in runs/sft-<domain>/final is the checkpoint DPO and GRPO start from
and use as their frozen reference.

    python train_sft.py --domain math
    python train_sft.py --domain code --max_length 2048
    python train_sft.py --domain math --model google/gemma-4-E2B --lora_r 64 --lr 1e-4 --epochs 2 \\
        --output_dir runs/gemma-e2b/sft-math

With --lora_r the base model stays frozen in bf16 and only low-rank adapters train. The adapter
is saved to <output_dir>/adapter, and the adapter merged into the base model to <output_dir>/final,
so evaluation and DPO/GRPO can load either one.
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
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

import prompts

# Attention and MLP projections of the text model only; skips any vision or audio tower
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=["math", "code", "kodcode", "math2"], default="math",
                   help="folder under data_dir; kodcode = function-style code split (prepare_kodcode.py), "
                        "math2 = Big-Math x NuminaMath math split (prepare_bigmath.py)")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B")
    p.add_argument("--output_dir", help="default: runs/sft-<domain>")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8, help="effective batch = batch_size x grad_accum")
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--max_train_rows", type=int, help="train on the first N rows only")
    p.add_argument("--max_steps", type=int, default=-1, help="stop early, for smoke tests")
    p.add_argument("--no_bf16", action="store_true", help="for GPUs or CPUs without bf16")
    p.add_argument("--lora_r", type=int, default=0, help="LoRA rank; 0 = full fine-tune")
    p.add_argument("--lora_alpha", type=int, help="default: 2 x lora_r")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_targets", default=LORA_TARGETS,
                   help="regex for the modules that get adapters (default: language-model attention and MLP)")
    args = p.parse_args()

    out = Path(args.output_dir or f"runs/sft-{args.domain}")
    folder = Path(args.data_dir) / args.domain
    data = load_dataset("json", data_files={
        "train": str(folder / "train.jsonl"),
        "validation": str(folder / "val.jsonl"),
    })
    data = data.select_columns(["prompt", "completion"])
    if args.max_train_rows:
        data["train"] = data["train"].select(range(min(args.max_train_rows, len(data["train"]))))

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    peft_config = None
    if args.lora_r:
        from peft import LoraConfig
        # Frozen bf16 base; the adapters train in fp32
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha or 2 * args.lora_r,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_targets,
            task_type="CAUSAL_LM",
        )
    else:
        # fp32 master weights; bf16 autocast below
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    config = SFTConfig(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=not args.no_bf16,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        logging_steps=10,
        report_to="none",
        seed=prompts.SEED,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tok,
        peft_config=peft_config,
    )
    if peft_config is not None:
        trainer.model.print_trainable_parameters()

    # Re-running after a timeout picks up from the last saved epoch
    last = get_last_checkpoint(str(out)) if out.exists() else None
    if last:
        print(f"resuming from {last}")
    start = time.time()
    result = trainer.train(resume_from_checkpoint=last)
    final_eval = trainer.evaluate()

    final = out / "final"
    if peft_config is not None:
        trainer.save_model(str(out / "adapter"))
        tok.save_pretrained(str(out / "adapter"))
        # Merged copy: loads like any other model
        trainer.model.merge_and_unload().save_pretrained(str(final))
    else:
        trainer.save_model(str(final))
    tok.save_pretrained(str(final))

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
    info = {
        "args": vars(args),
        "train_rows": len(data["train"]),
        "val_rows": len(data["validation"]),
        "train_loss": result.training_loss,
        "eval_loss": final_eval.get("eval_loss"),
        "steps": result.global_step,
        "minutes": round((time.time() - start) / 60, 1),
        "device": gpu,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            **({"peft": __import__("peft").__version__} if peft_config is not None else {}),
        },
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
