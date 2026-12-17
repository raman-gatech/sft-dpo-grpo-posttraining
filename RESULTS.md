# SFT baseline: results log

Rishikesh's part of the project (data splits, base models, SFT, and GRPO since Nov 26). Last updated Dec 1, 2026. The current datasets are KodCode (code) and math2 (Big-Math x NuminaMath); the OpenR1 and CodeContests sections below are the first attempt, kept as history.
How to run everything is in [README.md](README.md); this file records what was run and what came out.
Plain-language walkthrough of this run: https://claude.ai/artifact/9vAMHdbn5SUnZroum7tsL5 (source `Claude/sft-explainer.html`). Full layer-by-layer explainer down to the code: https://claude.ai/artifact/JyzmNCsNsN18kvDTyhY9z1 (source `Claude/milestone-deep-dive.html`). Team split agreed in `Project/Meetings/oct 21 granola.txt`. Results deck for a technical audience: https://claude.ai/artifact/925si1WnB92ihrFEHzmSiU.

## Status

| Item | State |
|---|---|
| Data splits | KodCode and math2, agreed by the team Nov 5-6. Copied to the shared ICE folder Nov 22. |
| Baselines and SFT, 3 models x 2 domains | Done Nov 5; SmolLM2 rerun with LoRA Nov 24. Results in the KodCode, math2 and SmolLM2 LoRA sections below. |
| Hand-off to Pranav (DPO) and Ram (GRPO) | Splits and all six SFT checkpoints copied Nov 22 to `/storage/ice-shared/cs7643/shared-group-project-data/sft-dpo-grpo/`, checked byte for byte against the originals. |
| GRPO, 3 models x 2 domains | Done Nov 27 (3,000 problems per run). Results in the GRPO section below; team folder `grpo/` since Dec 1. Ram's first runs (cut at 6 h) are in `grpo-6h-limit/`. |
| First datasets (OpenR1 math, CodeContests) | Done Oct 31, replaced Nov 5-6 as too hard: math B0 2.6%, B1 4.8%; code B0 0.0%, B1 0.6% pass@1. |

The originals are in `~/scratch/cs7643-project/code/runs/` on ICE, which is purged at the end of the semester; the shared folder holds the copies the team uses.

## Base model

`HuggingFaceTB/SmolLM2-1.7B` (base, Apache 2.0). Qwen and DeepSeek are banned on ICE (State of Georgia prohibited software list). `SmolLM2-360M` is the same family at Colab size.

## Data split (seed 7643)

**Math**, OpenR1-Math-220K default config, first 2 of 10 shards:

| | Problems |
|---|---|
| Raw | 18,748 |
| Dropped: not a word problem (MCQ, proof, other) | 3,242 |
| Dropped: answer never matched by math-verify | 3,604 |
| Dropped: longer than 1,024 tokens | 1,318 |
| Kept | 10,584 |
| Split | 9,884 train / 200 val / 500 test |

**Code**, CodeContests, first 10 of 39 train shards plus the official valid and test splits:

| | Train | Val | Test |
|---|---|---|---|
| Raw | 3,420 | 117 | 165 |
| Dropped: no Python 3 solution under 2,048 tokens | 1,380 | 23 | (kept, scored by tests) |
| Kept | 2,040 | 94 | 165 |

`data/processed/<domain>/manifest.json` has file hashes so teammates can confirm they use the same files.

## Training

Full fine-tune, loss on the solution only, lr 1e-5 cosine with 3% warmup, 3 epochs, effective batch 32 (4 x 8 accumulation), bf16 mixed precision, H100 80 GB.

| | Math | Code |
|---|---|---|
| Train rows | 9,884 | 2,040 |
| Steps | 927 | 192 |
| Training time | 37.9 min | 8.5 min |
| Average train loss | 0.721 | 0.718 |
| Val loss after epochs 1 / 2 / 3 | 0.796 / 0.781 / 0.784 | 0.754 / 0.744 / 0.745 |

Validation loss stopped improving after epoch 2 for both, so 2 epochs would do as well. Not worth rerunning for the milestone.

## Math results (all 500 test problems)

Greedy decoding, 768 new tokens, scored with math-verify (`quick_eval.py --n 500`). Outputs: `runs/eval500/{b0,b1}/quick_eval/`.

| Model | Accuracy | Answers ending in a boxed answer |
|---|---|---|
| B0: base SmolLM2-1.7B, 3-shot | 2.6% (13/500) | 42% |
| B1: SFT | **4.8%** (24/500) | 68% |

Paired: both right 2, only B0 11, only B1 22, both wrong 465. Exact McNemar p = 0.080: suggestive, not significant at 0.05 (one greedy run, one seed).

Output breakdown, B0 → B1: correct 13 → 24; boxed a wrong answer 199 → 318; stuck repeating 152 → 55; hit the token limit 59 → 31; no boxed answer, other 77 → 72. SFT mostly turned loops and run-ons into well-formed wrong answers.

## Code results (all 165 test problems)

`code_eval.py`: one greedy program per problem (1,024 new tokens), run on all public and private tests with time and memory limits, outputs compared token by token. Outputs: `runs/eval-code/{b0,b1}/`.

| Model | pass@1, all 165 | pass@1, verified 110 | passed public tests | syntax errors |
|---|---|---|---|---|
| B0: base model, zero-shot | 0.0% | 0.0% | 0 | 51 |
| B1: SFT | **0.6%** (1) | **0.9%** (1) | 3 | 10 |

B1's one solved problem: `1598_B. Groups`. Verdicts, B0 → B1: wrong answer 71 → 99, runtime error 43 → 54, syntax error 51 → 10, timeout 0 → 1.

Runner validation: the dataset's own Python 3 solutions pass 82% of val problems (77/94) and 91% of test problems (110/121). Failures are problems needing a multiple-answer or interactive judge, plus 2 Python timeouts on val. The "verified 110" column scores only test problems whose reference passes. Generated tests are not included, so pass@1 may be slightly optimistic.

## Gemma 4 comparison (LoRA SFT, Nov 5, 2026)

Pranav suggested trying Gemma 4 at the Oct 31 meeting. Same data split, same prompts, same eval scripts, base (not `-it`) checkpoints. Runs: `bash run_gemma.sh gemma-e2b google/gemma-4-E2B 3:00:00` and the same with `gemma-e4b` / `google/gemma-4-E4B` (jobs 6818430-6818441, all completed). Outputs: `runs/gemma-e2b/`, `runs/gemma-e4b/`.

**Not like-for-like with B1:** the SmolLM2 B1 is a full fine-tune; the Gemma runs are LoRA (r=64, alpha=128, dropout 0.05, lr 1e-4, 2 epochs, all attention and MLP projections in the language model, bf16 base). A full fine-tune of E2B needs about 82 GB, more than one 80 GB H100. Math max length 1,024 tokens, code 2,048.

| Model | Math B0 (3-shot) | Math B1 (SFT) | Code B0 pass@1 | Code B1 pass@1 |
|---|---|---|---|---|
| SmolLM2-1.7B (full FT) | 2.6% (13) | 4.8% (24) | 0.0% | 0.6% (1) |
| Gemma 4 E2B (LoRA) | 2.8% (14) | 5.2% (26) | 0.0% | 0.0% |
| Gemma 4 E4B (LoRA) | 6.6% (33) | **9.2%** (46) | 0.6% (1) | 0.0% |

Math, 500 test problems, exact McNemar: E4B B1 vs SmolLM2 B1 p = 0.002 (34 vs 12 discordant); E2B B1 vs SmolLM2 B1 p = 0.85 (no difference); E4B vs E2B p = 0.001. SFT vs its own base: E2B p = 0.043, E4B p = 0.085, SmolLM2 p = 0.080 (SFT adds about +2.4 to +2.6 points for all three). Code is at the floor for every model (0 or 1 of 165), so it cannot separate them.

Checkpoints on ICE: `runs/gemma-e{2,4}b/sft-{math,code}/final` (merged bf16, 9.6 GB E2B / 15 GB E4B for math) and `.../adapter` (400 MB / 564 MB). Not uploaded to Hugging Face yet.

## Is CodeContests the right code benchmark? More tries vs. an easier dataset (Nov 5, 2026)

Greedy pass@1 on CodeContests is 0 to 1 problem out of 165 for every model, which cannot separate methods. Two fixes were tested: more tries per problem, and a different, easier code dataset.

**More tries: sampled pass@k.** The SFT code models, 110 verified test problems (reference passes the runner), 32 samples each, temperature 0.8, top-p 0.95. `code_eval.py --n_samples 32` (`passk.sbatch`), unbiased estimator of Chen et al. 2021. Results: `runs/passk/<model>/summary.json`.

| Model after code SFT | pass@1 | pass@8 | pass@32 | Problems solved at least once | Easy 42 (rating <= 1200): pass@32 |
|---|---|---|---|---|---|
| SmolLM2-1.7B (full FT) | 0.03% | 0.2% | 0.9% | 1 | 0% (0 solved) |
| Gemma 4 E2B (LoRA) | 0.09% | 0.6% | 1.8% | 2 | 4.8% (2 solved) |
| Gemma 4 E4B (LoRA) | 0.23% | 1.7% | 5.5% | 6 | 7.1% (3 solved) |

Only 1, 3 and 8 of 3,520 samples per model passed. Even at 32 tries almost every problem has no correct sample, so GRPO groups would nearly all get zero reward, and differences of 1 to 6 problems out of 110 are noise.

**An easier dataset: base-model headroom.** 200 problems each, one greedy answer, base models, function-style tests (`prep_func_data.py`, `func_eval.py`, `func_eval.sbatch`). Problems whose reference program fails the runner are dropped first.

| Base model | AceCode zero-shot | AceCode 2-shot | KodCode zero-shot | KodCode 2-shot |
|---|---|---|---|---|
| SmolLM2-1.7B | 34.0% | 45.5% | 24.5% | 31.0% |
| Gemma 4 E2B | 31.5% | 54.0% | 20.0% | 35.5% |
| Gemma 4 E4B | 17.0% | 60.0% | 25.0% | 45.5% |

Zero-shot Gemma writes flat, unindented code on many problems (all 117 of E4B's 117 AceCode syntax errors; checked by token). The tokenizer is fine; SFT'd models do not do it. Two worked examples in the prompt (`--fewshot 2`) fix it, so the 2-shot columns are the fair ones. A bf16 batched-vs-single check (fp32 gives identical output, bf16 flips near-ties) shows Gemma batching is noise, not a padding bug.

Caveats: AceCode keeps only problems where a stored model completion passes all LLM-written tests (so noisy-test problems are gone); KodCode keeps easy and medium problems from the Leetcode/Evol/Data_Structure/Algorithm/Prefill/Filter-style subsets and drops Code_Contests, Taco and Codeforces. Both are short-function problems, not competitive programming. One run, small samples. No model was trained on either new dataset yet.

## KodCode code split (replaced CodeContests, built Nov 5, 2026)

**Agreed by the team on Nov 5-6 as the code dataset.** KodCode-V1 (KodCode/KodCode-V1, CC-BY-NC-4.0, 447K Python questions, each with a solution and pytest-style tests that were run against each other) was picked over AceCode-87K because its solutions are verified against its tests; AceCode's tests are LLM-written and only checked by whether some model's output passes them (55% of its problems had no passing completion). The questions are synthetic short-function problems, so call this "code generation", not competitive programming.

Built by `prepare_kodcode.py` / `build_kodcode.sbatch` (seed 7643): random sample of 13,000 problems from the 240,179 eligible ones (all subsets except Code_Contests, Taco, Codeforces, which overlap CodeContests; question + solution at most 3,500 characters), then every reference solution is run through our runner (`func_eval.py --reference`; 92.4% pass, 989 dropped) and the rest are split by `manifest.json`: **train 11,311 / val 200 / test 500** (test: 338 easy, 91 medium, 71 hard by GPT-4 pass-rate labels). Files: `data/processed/kodcode/{train,val,test}.jsonl`, every row has `prompt`, `completion`, `tests` (pytest source) and `reference`.

Accuracy on the 500 test problems, one greedy answer (`func_eval.py --n 500`, results in `runs/kodcode/<model>-b0|b1`). B0 = base model with 2 worked examples in the prompt (zero-shot Gemma writes unindented code); B1 = SFT, zero-shot prompt. SmolLM2 full fine-tune (3 epochs, lr 1e-5); Gemma LoRA (r 64, 2 epochs, lr 1e-4).

| Model | B0 | B1 (SFT) | Change | B1 easy / medium / hard |
|---|---|---|---|---|
| SmolLM2-1.7B | 27.6% | 48.0% | +20.4 (p = 4e-18) | 54.4 / 31.9 / 38.0 |
| Gemma 4 E2B | 34.5% | 49.6% | +15.1 (p = 1e-11) | 56.5 / 39.6 / 29.6 |
| Gemma 4 E4B | 48.2% | **61.9%** | +13.7 (p = 9e-10) | 68.9 / 51.6 / 41.4 |

Exact McNemar on the paired problems. After SFT, E4B beats SmolLM2 (p = 2e-10) and E2B (p = 2e-8); SmolLM2 and E2B are tied (p = 0.49). Compare math (SFT +2.4 points, borderline) and CodeContests (0 to 1 solved of 165): this benchmark has room to show differences between methods. Two problems are missing from some runs (499 instead of 500) because the per-job reference re-check flaked on them.

Caveats: SmolLM2 is a full fine-tune and Gemma is LoRA. B0 is 2-shot and B1 zero-shot, the same convention as math (3-shot base, zero-shot SFT). Single greedy run. Train and test problems come from one synthetic generator, so near-duplicates are possible (exact duplicates were removed). No DPO or GRPO has been run on it.

## Math: sampled pass@k and how many GRPO groups carry a signal (Nov 5, 2026)

SFT math models, first 200 test problems, 16 samples each, temperature 0.8 (`quick_eval.py --n_samples 16`, `mpassk.sbatch`, results in `runs/mpassk/`). "GRPO groups with signal" = share of random groups of 8 samples (one problem) with both right and wrong answers; GRPO learns nothing from the others.

| Model | pass@1 | pass@8 | pass@16 | Solved at least once | GRPO groups with signal |
|---|---|---|---|---|---|
| SmolLM2-1.7B | 4.6% | 19.2% | 25.0% | 50 of 200 | 19% |
| Gemma 4 E2B | 4.2% | 17.1% | 24.0% | 48 of 200 | 17% |
| Gemma 4 E4B | 6.8% | 25.3% | 35.0% | 70 of 200 | 25% |

Sampled pass@1 matches the greedy accuracy. On random math problems only 17 to 25% of GRPO groups carry a signal, so GRPO prompts should be filtered to problems the SFT model solves at least sometimes (about 75% of groups on those).

## Math split: Big-Math x NuminaMath ("math2", replaced OpenR1, Nov 5, 2026)

**Agreed by the team on Nov 5-6 as the math dataset.** Motivation: OpenR1 math is hard for small models (2.6 to 6.6% base accuracy), so SFT gains are small and few GRPO groups carry a signal. GSM8K was the first idea but is likely contaminated and near its ceiling, so this tries problems that are neither.

Big-Math-RL-Verified (SynthLabsAI, Apache-2.0, gated: accept terms on the Hugging Face page) has 251,122 problems with checkable answers and a Llama-3.1-8B solve rate, but **no worked solutions** (columns: problem, answer, source, domain, llama8b_solve_rate). `match_bigmath_numina.py` matches its problems back to NuminaMath-1.5 (Apache-2.0, has solutions) by problem text and checks the answers agree. Usable (valid solution, answer agrees, under 3,500 characters), of 500 sampled per source: orca_math 97.6% (83,215 problems), cn_k12 93.2% (63,609), aops_forum 70.6%, gsm8k 61%, openmath 52%, olympiads 0.8% (NuminaMath 1.5 re-parsed them), MATH 2.6%, HARP 8%, Omni-MATH 1%, and 0% for the 47,010 reformulated multiple-choice problems (new text, no solution). Big-Math decontaminated only against the MATH-500 and Omni-MATH test sets.

`prepare_bigmath.py` / `build_math2.sbatch` (seed 7643) builds `data/processed/math2/` from orca_math and cn_k12 only, in the same format as the OpenR1 split (id, prompt, completion, answer, n_tokens, source, plus `solve_rate`): **train 10,000 (5,000 each) / val 200 / test 500 (250 each)**, at most 1,024 tokens, mean Llama-8B solve rate 0.56 on test. Dropped candidates: 2 to 7% (no valid solution, answer disagreement, too long, no match).

Base-model baselines (3-shot, greedy, the 500 test problems; `quick_eval.py --domain math2`, results in `runs/math2/<model>-b0/`):

| Model | math2 accuracy | orca_math | cn_k12 | OpenR1 math (same models) |
|---|---|---|---|---|
| SmolLM2-1.7B | 17.0% | 24.8% | 9.2% | 2.6% |
| Gemma 4 E2B | 19.8% | 27.2% | 12.4% | 2.8% |
| Gemma 4 E4B | **40.4%** | 54.8% | 26.0% | 6.6% |

Exact McNemar: E4B beats SmolLM2 (p = 6e-26) and E2B (p = 2e-18); SmolLM2 and E2B are tied (p = 0.17). Accuracy rises with the Llama-8B solve rate (problems above 0.8: 35% / 37% / 74%; below 0.2: 3% / 8% / 8%). No model is at a floor or ceiling.

**After SFT** (`run_math2_sft.sh`: SmolLM2 full fine-tune, 3 epochs, lr 1e-5; Gemma LoRA r 64, 2 epochs, lr 1e-4; zero-shot, the 500 test problems, results in `runs/math2/<model>-b1/`):

| Model | B0 | B1 | Change | B1 orca_math | B1 cn_k12 |
|---|---|---|---|---|---|
| SmolLM2-1.7B | 17.0% | 27.0% | +10.0 (p = 7e-7) | 34.0% | 20.0% |
| Gemma 4 E2B | 19.8% | 25.8% | +6.0 (p = 0.004) | 35.6% | 16.0% |
| Gemma 4 E4B | 40.4% | **46.8%** | +6.4 (p = 0.005) | 63.2% | 30.4% |

After SFT, E4B beats SmolLM2 (p = 6e-17) and E2B (p = 4e-19); SmolLM2 and E2B are tied (p = 0.61). The SFT gains are 2 to 4 times those on OpenR1 math (+2.2 / +2.4 / +2.6) but smaller than on KodCode (+14 to +20).

**Sampled pass@k and GRPO signal** (SFT models, 200 test problems drawn with `--shuffle` from both sources, 16 samples, temperature 0.8; `mpassk.sbatch ... --domain math2 --shuffle`, results in `runs/mpassk2/<model>-b1-mixed/`):

| Model | pass@1 | pass@8 | pass@16 | Solved at least once | GRPO groups with signal (OpenR1 math) |
|---|---|---|---|---|---|
| SmolLM2-1.7B | 24.3% | 53.2% | 63.0% | 126 of 200 | **47%** (19%) |
| Gemma 4 E2B | 24.2% | 52.1% | 61.0% | 122 of 200 | **44%** (17%) |
| Gemma 4 E4B | 40.9% | 70.8% | 78.0% | 156 of 200 | **53%** (25%) |

Correction: a first pass@k run used the first 200 test problems, which are all orca_math (the file lists its two sources one after the other), so it overstated everything (SmolLM2 signal 55%). Those runs are in `runs/mpassk2/<model>-b1/` and should not be quoted. About half of all GRPO groups carry a signal here, against under a quarter on OpenR1, so GRPO needs far less prompt filtering. Caveats: SmolLM2 is a full fine-tune and Gemma is LoRA; single runs; no GSM8K reference point.

Operations note: the first E4B SFT run died when saving the merged model ("Disk quota exceeded", scratch at 288 of 300 GB). The adapter was intact, so `merge_adapter.py` redid only the merge after the redundant SmolLM2 trainer checkpoints of `sft-kodcode` and `sft-math2` were deleted (their `final` models and `trainer_state.json` are kept). Nov 25, 2026: the scratch copies of `sft-kodcode/final`, `sft-math2/final` (byte-identical copies are in the shared ICE folder), all Gemma `final` models and Gemma `checkpoint-*` folders were deleted. The Gemma adapters and each `trainer_state.json` are kept in the run folders; `merge_adapter.py` rebuilds a `final`.

## GRPO (Nov 26-27, 2026)

`train_grpo.py` + `grpo.sbatch` (TRL 1.17 `GRPOTrainer`, one H200 per run). Each run starts from the merged SFT model, trains a new LoRA adapter, and uses the SFT model as the KL reference. Rewards are the same checkers as the evaluation: 1 if correct, 0 if not (`check_rewards.py`: reference solutions score about 1, broken answers 0).

Settings, the same for all six runs:

| Setting | Value |
|---|---|
| Training problems | 3,000 per run, a seeded random subset of train (`random.Random(prompts.SEED).shuffle`, first 3,000; ids in `train_ids.json`), seen once (1 epoch) |
| Steps | 375 = 3,000 / 8 problems per step; 8 answers per problem (64 per generation call) |
| Learning rate | 1e-5 math, 3e-6 code; constant after 10 warmup steps |
| KL beta / clip eps | 0.04 / 0.2 |
| Sampling | temperature 0.8, top_p 0.95, max 768 tokens (math) / 512 (code) |
| LoRA | r 64, alpha 128, dropout 0, all attention and MLP projections |

Test accuracy (500 problems, greedy, same commands as SFT). p = exact McNemar on per-problem right/wrong vs SFT; Bonferroni cutoff over 6 tests is 0.0083.

| Model | Domain | Base | SFT | GRPO | GRPO vs SFT | Only GRPO right / only SFT right | p |
|---|---|---|---|---|---|---|---|
| SmolLM2-1.7B | math2 | 17.0 | 24.8 | 24.0 | -0.8 | 30 / 34 | 0.708 |
| Gemma 4 E2B | math2 | 19.8 | 25.8 | 26.2 | +0.4 | 35 / 33 | 0.904 |
| Gemma 4 E4B | math2 | 40.4 | 46.8 | 47.4 | +0.6 | 49 / 46 | 0.838 |
| SmolLM2-1.7B | kodcode | 27.6 | 44.3 | 47.0 | **+2.7** | 19 / 5 | **0.007** |
| Gemma 4 E2B | kodcode | 34.5 | 49.6 | 50.2 | +0.6 | 22 / 19 | 0.755 |
| Gemma 4 E4B | kodcode | 48.2 | 61.9 | 63.0 | +1.1 | 18 / 12 | 0.362 |

Only SmolLM2 code is significant; the other five changes are too small to tell apart from noise. Training reward barely moved and KL stayed at or below 0.015. Share of groups where all 8 answers agreed (no learning signal): 44-58%, so about 1,260-1,690 of the 3,000 problems carried a signal. Results in `runs/grpo/<name>/` (summary and run settings); adapters, logs and per-problem outputs in the team folder `grpo/<name>/`.

Notes:
- **Why code uses lr 3e-6.** A first KodCode run at 1e-5 degraded (syntax errors 1% to 6-10%, gradient-norm spikes up to 108) and was stopped at step 150.
- **Main limitation.** GRPO saw 3,000 problems once; SFT saw the full train set for 2 epochs. 3,000 was chosen to fit the remaining GPU time, not filtered by the SFT model.
- **Ram's first runs (`grpo-6h-limit`).** Code on the `ram-grpo` branch, results in `runs/grpo-6h-limit/` and the team folder `grpo-6h-limit/`. They used the whole train set but stopped at a 6-hour limit, so they saw only 604-2,236 problems (generation batch of 8 = one problem per generate call, cosine schedule planned for the full set, LoRA dropout 0.05). Test accuracy: SmolLM2 25.8 / 44.8, E2B 27.6 / 47.0, E4B 46.4 / 60.2 (math / code); none significant vs SFT. The runs above are the ones to report.

## SmolLM2 LoRA SFT rerun (Nov 24, 2026)

The milestone report said SmolLM2 would be retrained with LoRA so all three models are trained the same way. Same settings as Gemma (r 64, alpha 128, dropout 0.05, lr 1e-4, 2 epochs, 72.4M trainable parameters), same splits and evaluation. `smollm2_lora.sbatch`, jobs 7301734 (kodcode, 21.0 min training) and 7301735 (math2, 16.9 min). Results in `runs/kodcode/smollm2-lora-b1`, `runs/math2/smollm2-lora-b1`, `runs/mpassk2/smollm2-lora-b1-mixed`; adapters in the shared folder's `sft/smollm2-lora-{kodcode,math2}`. The two tables above keep the old full fine-tune row.

| Domain | B0 | Full fine-tune (Nov 5) | LoRA (Nov 24) | LoRA vs B0 | LoRA vs full | LoRA vs E2B | LoRA vs E4B |
|---|---|---|---|---|---|---|---|
| Math (500) | 17.0% | 27.0% | **24.8%** | p = 2e-4 | p = 0.28 | p = 0.69 | p = 3e-20 |
| Code (499) | 27.7% | 48.1% | **44.3%** | p = 4e-14 | p = 0.037 | p = 0.007 | p = 2e-16 |

Exact McNemar on the paired problems. Code numbers are on the 499 problems the reference check passed in this run, so B0 and the full fine-tune differ by 0.1 from the tables above. Math by source: orca_math 32.0%, cn_k12 17.6%. Code by difficulty: 51.2 / 30.8 / 28.6 (easy / medium / hard). Sampled math (200 mixed problems, 16 samples): pass@1 22.6%, pass@8 51.8%, pass@16 60.5%, 121 of 200 solved at least once, GRPO groups with signal 47%. Validation loss, full vs LoRA: math 0.451 vs 0.454, code 0.257 vs 0.254.

What changes: with the same training method, E2B beats SmolLM2 on code; the "tied" result at the milestone came from comparing a full fine-tune with LoRA. Math is still a tie. Full and LoRA used different learning rates and epochs (1e-5 x 3 vs 1e-4 x 2) and no tuning was done, so this does not show that LoRA is worse in general. Single greedy runs.

Check: both adapters were reloaded from the shared folder, merged and re-run (job 7302792): code 96 of 96 verdicts the same, math 99 of 100 (batched bf16 decoding is not bit-exact).

## First quick math check (200 problems, superseded)

200 problems from the math test split, greedy decoding, 768 new tokens, scored with math-verify. This is a sanity check, not the team's shared evaluation.

| Model | Accuracy |
|---|---|
| B0: base SmolLM2-1.7B, 3-shot | 1.5% (3/200) |
| B1: SFT | **5.0%** (10/200) |

B1 output breakdown: 10 correct; 133 boxed a wrong answer; 22 got stuck repeating; 9 hit the 768-token limit; 26 ended without a boxed answer for other reasons. Per-problem outputs: `runs/sft-math/quick_eval/outputs.jsonl`.

Paired comparison on the same 200 problems: SFT solved 9 the base model missed, the base model solved 2 that SFT missed, both solved 1. Exact McNemar test p = 0.065, so the improvement is suggestive but not significant at 0.05; run both on all 500 test problems for the report. Answers ending in a boxed answer: B0 46%, B1 72%.

Code was scored later with `code_eval.py` (see Code results).

## Known data issues (for the final report; fixing them changes the split, so agree with the team first)

- **Answer-first solutions.** Some OpenR1 reference solutions open with "Answer: X" before the reasoning, and the SFT model copies the habit. Strip those lines from training targets and retrain.
- **Answers inside problems.** 53 train and 2 test problems contain an "Answer:" line in the problem text. None of the 200 quick-check problems do, so the 5% is unaffected.
- **Image problems.** 190 train and 4 test problems reference an image the model can't see.
- **Code problems without a statement.** 20 of 2,040 code training problems (mostly from AIZU) contain only an example, no problem text. Val and test are unaffected. Drop them in the next version of the split.
- **Code difficulty.** Full CodeContests is likely too hard for a 1.7B model (pass@1 near 0%). Consider filtering by `cf_rating`.
- **GRPO signal.** At ~5% solve rate, most GRPO groups of 8 samples will be all wrong. Train GRPO on problems the SFT model sometimes solves.

## ICE log

| Job | What | Result |
|---|---|---|
| (login node) | `prepare_data.py` in `setup_ice.sh` | Killed: login node caps users at 4 GB / 1 CPU. Moved data processing into the GPU job. |
| (login node) | CodeContests download, 8 parallel workers | Killed, same cap. Fixed with `--max-workers 1`. |
| 6669139 | Math SFT + quick check | Completed |
| 6669336 | Code SFT | Failed at startup: "CUDA-capable device(s) is/are busy or unavailable" on `atl1-1-03-010-30-0` (bad GPU) |
| 6669364 | Code SFT, resubmitted excluding that node | Completed |
| 6672618 | B0 quick check, 3-shot | Completed (6.7 min, no queue wait) |
| 6692806 / 6692807 | B0 / B1 math, all 500 test problems | Completed. `sbatch --test-only` had estimated a 20-hour wait; both started immediately. |
| 6692829 / 6692828 | B0 / B1 code pass@1 | Completed |

Lost SSH connections (VPN drops) did not affect any batch job.

## Open items

1. **Hand-off.** Splits and SFT checkpoints are in the shared ICE folder (see the README). Pranav and Ram can read it and have write access to `dpo/` and `grpo/` (Nov 22). For anyone not on ICE, the six SFT adapters and the `math2`/`kodcode` splits are also in the private Hugging Face repo `cs-7643-alignment-project/sft-adapters` (uploaded Nov 29, same files and layout as the ICE folder, minus `training_args.bin`). The org's other two repos, `smollm2-1.7b-sft-math` and `smollm2-1.7b-sft-code`, hold the first datasets' SmolLM2 models; kept for the history, don't start from them.
2. **SmolLM2 LoRA SFT rerun:** done Nov 24. DPO and GRPO on SmolLM2 should start from `sft/smollm2-lora-<domain>`. The old full fine-tunes were renamed `sft/DONT-USE-fullft-smollm2-<domain>` (Nov 25).
3. **DPO, GRPO and the checkers should import `prompts.py`** so all methods use the same prompt and answer format.
4. **Batched bf16 greedy decoding isn't bit-exact:** one of the first 200 answers changed between the 200- and 500-problem runs (B1 10 → 9 correct on those 200). Report the 500-problem numbers.
5. **Still open from the Oct 21 meeting:** owner of the shared evaluation, the Piazza question on libraries vs. from-scratch, and the report split.
