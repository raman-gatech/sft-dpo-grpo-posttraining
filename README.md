# Comparing SFT, DPO, and GRPO for Coding and Mathematics

[![CI](https://github.com/raman-gatech/sft-dpo-grpo-posttraining/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-gatech/sft-dpo-grpo-posttraining/actions/workflows/ci.yml)
[![Pages](https://github.com/raman-gatech/sft-dpo-grpo-posttraining/actions/workflows/pages.yml/badge.svg)](https://github.com/raman-gatech/sft-dpo-grpo-posttraining/actions/workflows/pages.yml)

Project site: [raman-gatech.github.io/sft-dpo-grpo-posttraining](https://raman-gatech.github.io/sft-dpo-grpo-posttraining/)

A controlled post-training study comparing **Supervised Fine-Tuning (SFT)**, offline **Direct Preference Optimization (DPO)**, and online **Group Relative Policy Optimization (GRPO)** across three small open language models (**SmolLM2-1.7B**, **Gemma 4 E2B**, and **Gemma 4 E4B**) on two verifiable reasoning domains: **Big-Math (`math2`)** and **KodCode (`kodcode`)**.

Every DPO and GRPO run starts from the exact same merged LoRA SFT checkpoint ($\pi_{\text{SFT}} = \pi_{\text{ref}}$), trains a fresh rank-64 LoRA adapter on the same **3,000 prompts** (seed `7643`), and is evaluated greedily on **500 held-out test problems** per domain using deterministic verifiers (`math-verify` and sandboxed `pytest`).

![Main test accuracy comparison across Base, LoRA SFT, LoRA DPO, and LoRA GRPO](figures/fig1_main_comparison.png)

## Headline Results (500 Held-Out Test Problems / Domain)

Math reports final-answer accuracy (`math-verify`); code reports `pass@1` (passing all unit tests in an isolated subprocess with a 20s / 2 GB limit).

| Model | Domain | Base | LoRA SFT | LoRA DPO | LoRA GRPO (3k) | DPO $-$ SFT | GRPO $-$ SFT |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-1.7B | `math2` | 17.0% | 24.8% | **26.0%** | 24.0% | $+1.2$ | $-0.8$ |
| Gemma 4 E2B | `math2` | 19.8% | 25.8% | 24.8% | **26.2%** | $-1.0$ | $+0.4$ |
| Gemma 4 E4B | `math2` | 40.4% | 46.8% | 46.8% | **47.4%** | $0.0$ | $+0.6$ |
| SmolLM2-1.7B | `kodcode` | 27.6% | 44.3% | 44.1% | **47.0%** | $-0.2$ | **$+2.7$** |
| Gemma 4 E2B | `kodcode` | 34.5% | 49.6% | 49.1% | **50.2%** | $-0.5$ | $+0.6$ |
| Gemma 4 E4B | `kodcode` | 48.2% | 61.9% | **63.4%** | 63.0% | $+1.5$ | $+1.1$ |

### Key Findings

- **SFT drives nearly all gains:** LoRA SFT improves accuracy by **+6.0 to +7.8 pts** on math and **+13.7 to +16.7 pts** on code; post-SFT DPO and GRPO shift scores by **−1.0 to +2.7 pts**.
- **Domain outweighs post-SFT algorithm (H2 confirmed):** Average gains over base are **6.7–6.8 pts** on math vs. **15.2–16.6 pts** on code (an 8.4–9.8 pt domain gap vs. $\le 1.5$ pt method gap).
- **GRPO shines most consistently on verifiable code:** GRPO beats SFT on all three coding models (led by **+2.7 pts** on SmolLM2-1.7B), and scaling from 6-hour runs (`lr=1e-5`) to 3,000-problem runs (`lr=3e-6`, `gen_bs=64`) lifted KodCode by **+2.2% to +3.2%** across all three models.
- **Zero-variance bottleneck & failure modes:** Switching from overly hard competition datasets (`OpenR1-Math`, `CodeContests`, $<10\%$ active groups) to difficulty-matched `math2`/`kodcode` raised active mixed-reward GRPO groups ($\sigma_r > 0$) to **42.7%–54.1%**. Syntax errors fell to **0.8%–2.0%**, leaving logical `wrong answer` errors (30.8%–47.1%) as the primary bottleneck.

## Unified Pipeline

![Unified Merge-Then-New-LoRA training and evaluation pipeline](figures/fig2_pipeline.png)

Merging the Stage-1 SFT LoRA adapter into the frozen bf16 base model and attaching a fresh rank-64 LoRA adapter for Stage 2 lets TRL recover the frozen reference policy $\pi_{\text{ref}}$ simply by toggling off the Stage-2 adapter—avoiding a second full model copy in VRAM while keeping trainable parameter counts identical across SFT, DPO, and GRPO.

## Repository Layout

```text
.
├── prompts.py                 # Shared prompt templates & extraction across all stages
├── train_sft.py               # Stage 1: LoRA SFT (r=64, alpha=128, 2 epochs)
├── merge_adapter.py           # Merge Stage-1 LoRA into base to form pi_SFT / pi_ref
├── sample_for_dpo.py          # Sample 8 responses per prompt from pi_SFT
├── build_dpo_pairs.py         # Verify & pair passing/failing responses for DPO
├── train_dpo.py               # Stage 2A: Offline LoRA DPO (beta=0.1, lr=3e-6)
├── train_grpo.py              # Stage 2B: Online LoRA GRPO (G=8, eps=0.2, beta_KL=0.04)
├── func_eval.py               # Sandboxed parallel pytest/assert runner (KodCode)
├── quick_eval.py              # Deterministic math-verify evaluator (Big-Math)
├── check_rewards.py           # Reference-vs-broken reward sanity check
├── prepare_*.py               # Dataset filtering, matching, and split builders
├── slurm/                     # Slurm batch templates for NVIDIA L40S/H100/H200 runs
├── runs/                      # Lightweight JSON evaluation summaries & run metadata
├── figures/                   # High-resolution analysis charts
├── tests/                     # Unit tests for prompts, sandboxing verifiers, and artifacts
├── site/                      # Static GitHub Pages results site
└── RESULTS.md                 # Full experimental ledger across all runs and ablations
```

## Quick Start (CPU Verification & Tests)

GPU training requires PyTorch + CUDA (`requirements.txt`). Prompt formatting, sandboxed code execution verifiers, and stored result summaries can be tested on any CPU machine:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install pytest
python -m pytest -q
```

### GPU Training Workflow (Summary)

```bash
# 1. Stage 1: LoRA SFT & merge
python train_sft.py --domain kodcode --model google/gemma-4-E4B --output_dir runs/sft/gemma-e4b-kodcode
python merge_adapter.py --base google/gemma-4-E4B --adapter runs/sft/gemma-e4b-kodcode --out models/gemma-e4b-kodcode

# 2A. Stage 2A: Offline DPO (sample -> pair -> train)
python sample_for_dpo.py --domain kodcode --model models/gemma-e4b-kodcode --out runs/dpo/samples
python build_dpo_pairs.py --domain kodcode --samples runs/dpo/samples --out runs/dpo/pairs
python train_dpo.py --domain kodcode --model models/gemma-e4b-kodcode --pairs runs/dpo/pairs --output_dir runs/dpo/gemma-e4b-kodcode

# 2B. Stage 2B: Online GRPO (G=8 live rollouts with deterministic verifiers)
python train_grpo.py --domain kodcode --model models/gemma-e4b-kodcode --output_dir runs/grpo/gemma-e4b-kodcode
```

## Team & Attribution

Georgia Tech CS 7643 (Deep Learning) Final Project:

- **Rishikesh Donthula** — Dataset construction and splits (`math2`, `kodcode`), base model selection, shared evaluation harness, baseline & SFT runs, and 3,000-problem H200 GRPO runs.
- **Ramanathan Swaminathan** — GRPO training pipeline design, parallel deterministic reward verification, 6-hour LoRA GRPO ablation suite across all 6 model–domain pairs, visualizations, and failure analysis.
- **Pranav Virupaksha** — Offline DPO pair-mining and training pipeline, DPO learning-rate ablations across all 6 model–domain pairs, and evaluation analysis.

## License

Source code and documentation are released under the [MIT License](LICENSE). Third-party pretrained models (SmolLM2, Gemma 4) and datasets (Big-Math, NuminaMath-1.5, KodCode) retain their respective licenses.
