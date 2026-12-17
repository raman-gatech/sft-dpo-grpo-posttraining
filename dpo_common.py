"""Loading the SFT policy for DPO: straight from the shared folder's adapter, merged in memory.

The shared folder holds only SFT LoRA adapters. Merging one into its base model in memory
(bf16, same operation as merge_adapter.py) gives the same weights as the saved merged copy, without
writing 3-16 GB per model to scratch. Everything DPO does (sampling, training, evaluation) starts
from this model.
"""
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from train_sft import LORA_TARGETS

# SmolLM2 layers are model.layers.*, with no "language_model" in the name, so the Gemma pattern matches nothing
LLAMA_LORA_TARGETS = r".*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def add_model_args(p):
    p.add_argument("--base", help="base model id, e.g. google/gemma-4-E2B (with --sft_adapter)")
    p.add_argument("--sft_adapter", help="SFT LoRA adapter folder (the shared folder's sft/<model>-<domain>)")
    p.add_argument("--model", help="alternative: an already merged SFT model folder")


def load_sft(args, device=None):
    """(tokenizer, merged SFT model in bf16)."""
    if args.model:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    else:
        if not (args.base and args.sft_adapter):
            raise SystemExit("pass --base and --sft_adapter, or --model")
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, args.sft_adapter).merge_and_unload()
        try:
            tok = AutoTokenizer.from_pretrained(args.sft_adapter)
        except Exception:
            tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if device:
        model = model.to(device)
    return tok, model


def lora_targets(args):
    """The same LoRA target modules SFT used for this model family."""
    name = args.base or args.model
    kind = AutoConfig.from_pretrained(name).model_type
    return LORA_TARGETS if "gemma" in kind else LLAMA_LORA_TARGETS
