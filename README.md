# VeriRL: Verifiable Reasoning Post-Training Engine & RLVR Study

[![CI](https://github.com/raman-gatech/VeriRL/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-gatech/VeriRL/actions/workflows/ci.yml)
[![Pages](https://github.com/raman-gatech/VeriRL/actions/workflows/pages.yml/badge.svg)](https://github.com/raman-gatech/VeriRL/actions/workflows/pages.yml)

**Live Interactive Showcase:** [raman-gatech.github.io/VeriRL](https://raman-gatech.github.io/VeriRL/) · **7-Page Technical Report (PDF):** [docs/VeriRL_Technical_Report.pdf](docs/VeriRL_Technical_Report.pdf)

**VeriRL** is a controlled two-phase post-training engine and empirical study comparing **Supervised Fine-Tuning (SFT)**, offline & iterative **Direct Preference Optimization (DPO)**, and online **RLVR (GRPO, Dr. GRPO, DAPO + Clip-Higher)** across **SmolLM2-1.7B**, **Gemma 4 E2B**, and **Gemma 4 E4B** on verifiable mathematics (**Big-Math `math2`**) and executable Python (**KodCode `kodcode`**) — spanning **46 H200/H100/A100 experiments** and a standalone from-scratch PyTorch RLVR core ([grpo_core.py](grpo_core.py)).

Every DPO and GRPO run starts from the exact same merged LoRA SFT checkpoint ($\pi_{\text{SFT}} = \pi_{\text{ref}}$), trains a fresh rank-64 LoRA adapter on the same **3,000 prompts** (seed `7643`), and is evaluated greedily on **500 held-out test problems** per domain using deterministic verifiers (`math-verify` and isolated subprocess `pytest` with child-side `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE` and process-group timeout termination).

![Main test accuracy comparison across Base, LoRA SFT, LoRA DPO, and LoRA GRPO](figures/fig1_main_comparison.png)

## Headline Results (500 Held-Out Test Problems / Domain)

Math reports final-answer accuracy (`math-verify`); code reports `pass@1` (passing all unit tests in a resource-limited subprocess with a 20s / 2 GB limit). Every cell across Base, LoRA SFT, LoRA DPO, and LoRA GRPO loads directly from raw committed JSON summaries in `runs/`.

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
- **GRPO shines most consistently on verifiable code (with clear Phase-2 headroom):** GRPO beats SFT on all three coding models (led by **+2.7 pts**, exact McNemar $p=0.007$, on SmolLM2-1.7B). Moving from the initial 6-hour L40S runs (`gen_bs=8`, code `lr=1e-5`, 976–2,236 prompts) to the 3,000-problem H200 regime (`gen_bs=64`, code `lr=3e-6`, `dropout=0`) lifted KodCode by **+2.2 to +3.2 pts** across all three models. Even so, Phase-1 GRPO ran only 375 steps with $\text{KL} \le 0.015$, `num_iterations=1` (rendering PPO clipping inactive), and 42.5%–68.8% zero-variance groups—motivating our Phase-2 RLVR extensions (`grpo_core.py`, DAPO/Dr. GRPO, active prompt mining, fractional test rewards, `pass@k`, and OOD evaluation).
- **Zero-variance bottleneck & failure modes:** Switching from overly hard competition datasets (**CodeContests** `0.2%–1.7%` `pass@8`; **OpenR1-Math** `17.0%–25.1%` mixed groups) to difficulty-matched `math2`/`kodcode` raised observed active mixed-reward GRPO groups ($\sigma_r > 0$) to **42.7%–54.1%**. Syntax errors fell to **0.8%–2.0%**, leaving logical `wrong answer` errors (31.6%–44.8% across GRPO 3k) as the primary bottleneck.

## Phase-2 RLVR v2 Extension (Dr. GRPO, DAPO, OOD Transfer, `pass@k` & Full-FT)

To move beyond the under-tuned Phase-1 GRPO baseline ($\beta=0.04$, $\mu=1$, 375 steps, zero-variance unfiltered prompts), we implemented a standalone from-scratch PyTorch RLVR core ([grpo_core.py](grpo_core.py)), extended [train_grpo.py](train_grpo.py) with **Dr. GRPO**, **DAPO + Clip-Higher**, multi-iteration updates ($\mu=2$), fractional `pytest` rewards, difficulty-filtered curricula, and full-parameter RLVR (`--lora_r 0`), and executed **22 controlled H100/A100 experiments** on PACE ICE (`runs/phase2/`).

![Controlled RLVR ablation ladder and training dynamics](figures/phase2/fig6_rlvr_ablation_dynamics.png)

### 1. Single-Variable RLVR Ablation Ladder — Gemma 4 E4B (`kodcode`, `n=500`)

| Config | Objective & Key Settings | Overall `pass@1` | Easy / Med / Hard | Steps | Final KL |
|---|---|---:|---|---:|---:|
| Phase-1 LoRA SFT | Reference $\pi_{\text{SFT}}$ | 61.9% | 68.9 / 51.6 / 41.4 | — | — |
| Phase-1 GRPO (3k) | Legacy GRPO ($\beta=0.04, \mu=1$, 3k) | 63.0% | 70.1 / 51.6 / 43.7 | 375 | 0.0053 |
| `A_scale` | Legacy GRPO ($\beta=0.04, \mu=1$, 6k) | 61.6% | 67.8 / 54.9 / 40.8 | 280 | 0.0031 |
| **`B_drgrpo`** | **Dr. GRPO ($\beta=0.005, \mu=1$, binary)** | **64.0%** | **70.1** / 53.8 / 47.9 | 452 | 0.0105 |
| `C_dapo` | DAPO + Clip-Higher `0.28` ($\beta=0.0, \mu=2$) | 60.7% | 64.8 / 54.9 / 48.6 | 439 | 0.0000 |
| **`G_dapo_kl`** | **DAPO + Clip-Higher `0.28` ($\beta=0.005, \mu=2$)** | **63.9%** | 69.5 / 53.8 / **50.0** | 735 | 0.0197 |
| `E_dense` | DAPO ($\beta=0.0$) + Fractional `pytest` | 60.5% | 65.7 / 49.5 / **50.0** | 466 | 0.0000 |
| `F_drgrpo_dense` | Dr. GRPO ($\beta=0.005$) + Fractional `pytest` | 61.2% | 66.6 / 51.6 / 47.9 | 483 | 0.0131 |

- **Light KL ($\beta=0.005$) is critical at 4B scale:** Removing KL entirely (`C_dapo`, $\beta=0$) causes Easy-problem drift (`64.8%`); restoring $\beta=0.005$ (`G_dapo_kl`) recovers **+3.21 pts** (`60.7% → 63.9%`, McNemar $p=0.081$) while keeping **50.0% Hard `pass@1` (+8.6 pts over SFT)**.
- **Fractional partial-credit reward misspecification:** Partial `pytest` credit boosts active groups (`41.5% → 52.7%`) and Hard accuracy (`47.9%–50.0%`), yet drops strict binary `pass@1` by **−2.8 pts** vs. `B_drgrpo` ($p=0.054$) because partial passes get positive advantage on Easy/Medium problems.

### 2. Exploration vs. Sharpening (`pass@k`), OOD Transfer & Asymmetric Forgetting

![pass@k scaling curves across Gemma 4 E4B and SmolLM2-1.7B](figures/phase2/fig5_passk_scaling.png)

![Out-of-distribution generalization and cross-domain forgetting](figures/phase2/fig7_ood_and_forgetting.png)

- **Clip-Higher (`G_dapo_kl`) prevents entropy collapse on Hard code:** Achieves the highest sampled `pass@1` (`62.8%`, +3.9 over SFT `59.0%`) while preserving `pass@32` (`86.5%`), lifting **Hard `pass@32` by +7.4 pts** (`77.8% → 85.2%`) and setting a new **HumanEval OOD high of 58.5% (+3.1 over SFT, +10.4 over Base, $p=0.0137$)**.
- **Dr. GRPO (`B_drgrpo`) maximizes MBPP (`55.3%`, +2.3 over SFT) and reverses SFT cross-domain math forgetting** (`40.4% → 44.0%` on `math2`, beating Base `42.0%`).
- **Curriculum Math RLVR (`e4b_math_v2`) sets a new all-time math record and transfers significantly OOD:** Filtering Big-Math to `solve_rate ∈ [0.15, 0.85]` raises active groups to **69.9%**, lifts `math2` to **48.4%** (+2.4 vs. unfiltered legacy control `46.0%`), improves sampled `math2 pass@1` by **+4.6 pts** (`41.3% → 46.0%`, `pass@32` `81.5% → 82.0%`), lifts **GSM8K** (`74.6% → 76.4%`), and drives a **statistically significant +5.0 pt OOD jump on MATH-500** (`28.0% → 33.0%`, exact McNemar $p=0.0124$, +59/−34). Unlike code RLVR (`KL=0.0105`), math RLVR ran at ~6× higher KL (`0.0596`) and further reduced cross-domain KodCode (`45.2% → 42.8%`).
- **Capacity-dependent `pass@k` expansion (SmolLM2-1.7B):** On 1.7B, Dr. GRPO lifts **both** `pass@1` (`38.6% → 39.7%`, greedy `44.3% → 47.0%`) and **`pass@32` (`75.5% → 80.0%`, +4.5 pts)** — genuine capability expansion on an under-converged model.

### 3. Wave-3 Extensions: LoRA vs. Full-FT RLVR, Iterative Online DPO & Systems Profile

![Wave-3 extensions and systems throughput profile](figures/phase2/fig8_wave3_extensions.png)

- **LoRA `r=64` matches Full-FT RLVR on SmolLM2-1.7B:** Full-FT (`--lora_r 0`, fp32 master weights + bf16 autocast, `lr=2e-6`) scores **47.4%** vs. LoRA `r=64` **47.0%** (paired McNemar $p=0.892$, 28 vs. 26 discordant), while LoRA outperforms Full-FT on Hard problems (**33.8%** vs. **28.2%**, +5.6 pts) and trains ~20% faster.
- **Online RLVR beats 2-Round Iterative Online DPO:** Round 1 (`62.5%`, 1,392 pairs) → Round 2 (`62.4%`, 1,371 pairs, $p=1.00$) preserves diversity (`uniq=0.902`, `pass@32=88.0%`) but plateaus on `pass@1` (`59.0%` sampled, `62.4%` greedy), trailing `B_drgrpo` (`64.0%`) and `G_dapo_kl` (`63.9%`) especially on Hard problems (`43.7%` vs. `47.9%–50.0%`).
- **Systems Throughput Profile (A100 80GB, 64 rollouts/opt-step):** Native closing-fence EOS stopping (`--stop_at_fence`) + `bs=16, ga=4` hits the Pareto knee (**46.7 rollouts/min**, `28.7 GB` VRAM vs. `44.8 rollouts/min` at `bs=8 no-stop` and `35.2 GB` VRAM for zero extra speedup at `bs=32`), confirming HF `generate()` rollout latency dominates step time and motivating async vLLM/SGLang engines.

## Unified Pipeline

![Unified Merge-Then-New-LoRA training and evaluation pipeline](figures/fig2_pipeline.png)

Merging the Stage-1 SFT LoRA adapter into the frozen bf16 base model and attaching a fresh rank-64 LoRA adapter for Stage 2 lets TRL recover the frozen reference policy $\pi_{\text{ref}}$ simply by toggling off the Stage-2 adapter—avoiding a second full model copy in VRAM while keeping trainable parameter counts identical across SFT, DPO, and GRPO.

## Repository Layout

```text
.
├── prompts.py                 # Shared prompt templates, extraction & math truncation
├── train_sft.py               # Stage 1: LoRA SFT (r=64, alpha=128, 2 epochs)
├── merge_adapter.py           # Merge Stage-1 LoRA into base to form pi_SFT / pi_ref
├── sample_for_dpo.py          # Sample 8 responses per prompt from pi_SFT
├── build_dpo_pairs.py         # Verify & pair passing/failing responses for DPO
├── train_dpo.py               # Stage 2A: Offline LoRA DPO (beta=0.1, lora_dropout=0.0)
├── train_grpo.py              # Stage 2B: Online RLVR (GRPO / Dr. GRPO / DAPO, LoRA or full-FT)
├── grpo_core.py               # From-scratch PyTorch RLVR core (k3 KL, Clip-Higher, dynamic sampling)
├── func_eval.py               # Isolated subprocess pytest/assert runner (greedy + pass@k + fractional)
├── quick_eval.py              # Deterministic math-verify evaluator (greedy + pass@k)
├── ood_eval.py                # Out-of-distribution evaluator (GSM8K, MATH-500, HumanEval, MBPP)
├── mine_active_prompts.py     # Active mixed-reward (0 < pass < G) prompt miner for GRPO/DAPO
├── check_rewards.py           # Reference-vs-broken reward sanity check
├── prepare_*.py               # Dataset filtering, matching, and split builders
├── scripts/plot_figures.py    # Reproducible figure builder from runs/ JSON artifacts
├── scripts/build_site.py      # Static GitHub Pages site builder
├── slurm/                     # Parameterized Slurm batch templates (+ slurm/sprint/ Phase-2 waves)
├── runs/                      # Lightweight JSON evaluation summaries & run metadata
├── figures/                   # High-resolution analysis charts (generated by plot_figures.py)
├── tests/                     # Unit tests for prompts, verifiers, DPO, RLVR core & artifacts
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
