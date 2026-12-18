"""Unit tests for prompts, resource-limited code verifiers, DPO pairing, RLVR helpers, OOD eval, and artifacts."""
import json
from math import comb
from pathlib import Path

import build_dpo_pairs
import code_eval
import func_eval
import mine_active_prompts
import ood_eval
import prompts
import train_grpo

ROOT = Path(__file__).resolve().parents[1]


def test_math_prompt_completion_and_next_problem_strip():
    p = prompts.math_prompt("  What is 2 + 2?  ")
    assert "Problem: What is 2 + 2?" in p
    assert p.endswith("Solution:")

    c1 = prompts.math_completion("## Solution:\nSolution: 2 + 2 = 4.", "4")
    assert "\\boxed{4}" in c1
    assert not c1.lstrip().startswith("Solution:")

    c2 = prompts.math_completion("We get $\\boxed{42}$.", "42")
    assert c2.count("\\boxed") == 1

    runon = "Answer is $\\boxed{4}$.\n\n\nSolve the following math problem..."
    assert prompts.strip_next_problem(runon) == "Answer is $\\boxed{4}$."


def test_func_prompt_and_extract_code():
    p = prompts.func_prompt("Write add(a, b).")
    assert p.endswith("```python\n")
    raw = "def add(a, b):\n    return a + b\n```\nextra trailing text"
    assert prompts.extract_code(raw) == "def add(a, b):\n    return a + b\n"
    prefix = prompts.func_fewshot_prefix(2)
    assert "count_vowels" in prefix and "second_largest" in prefix


def test_run_assert_verdicts():
    tests = ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"]
    verdict, passed = func_eval.run_assert("def add(a, b):\n    return a + b\n", tests, 5, 512 * 1024 * 1024)
    assert verdict == "passed" and passed == 2

    verdict, passed = func_eval.run_assert("def add(a, b):\n    return 3\n", tests, 5, 512 * 1024 * 1024)
    assert verdict == "wrong answer" and passed == 1

    verdict, passed = func_eval.run_assert("def add(a, b)\n    return a + b", tests, 5, 512 * 1024 * 1024)
    assert verdict == "syntax error" and passed == 0

    verdict, passed = func_eval.run_assert("   ", tests, 5, 512 * 1024 * 1024)
    assert verdict == "no code" and passed == 0


def test_run_pytest_binary_and_fractional_detailed():
    test_src = (
        "from solution import f\n"
        "def test_1(): assert f(2) == 4\n"
        "def test_2(): assert f(3) == 9\n"
        "def test_3(): assert f(0) == 0\n"
    )
    verdict, _ = func_eval.run_pytest("def f(x):\n    return x * x\n", test_src, 10, 512 * 1024 * 1024)
    assert verdict == "passed"

    # Partial solution passes 2 of 3 tests (x=2 and x=0, fails x=3)
    verdict, passed, total = func_eval.run_pytest_detailed(
        "def f(x):\n    return 2 * x\n", test_src, 10, 512 * 1024 * 1024, stop_fast=False,
    )
    assert verdict == "wrong answer" and passed == 2 and total == 3

    verdict, passed, total = func_eval.run_pytest_detailed(
        "def f(x):\n    while True: pass\n", test_src, 1, 512 * 1024 * 1024, stop_fast=False,
    )
    assert verdict == "timeout" and passed == 0 and total == 0


def test_pass_at_k_and_mixed_group_share_exact():
    assert code_eval.pass_at_k(16, 0, 1) == 0.0
    assert code_eval.pass_at_k(16, 16, 1) == 1.0
    assert abs(code_eval.pass_at_k(16, 4, 1) - 0.25) < 1e-12
    assert code_eval.pass_at_k(16, 10, 8) == 1.0

    # All-wrong or all-right counts carry zero GRPO group variance
    assert code_eval.mixed_group_share([0, 16], 16, g=8) == 0.0
    expected_half = 1.0 - 2 * comb(8, 8) / comb(16, 8)
    assert abs(code_eval.mixed_group_share([8], 16, g=8) - expected_half) < 1e-12


def test_dpo_pair_builder_and_safe_math_verifier():
    # Safe verifier strips follow-up problem and catches parser errors
    called = []

    def fake_parse(s):
        called.append(s)
        if "BAD_LATEX" in s:
            raise ValueError("malformed")
        return s.strip("$")

    assert build_dpo_pairs.verify_math_safe(
        "42\n\n\nSolve the following next problem 99", "42",
        parse_fn=fake_parse, verify_fn=lambda a, b: a == b,
    )
    assert not build_dpo_pairs.verify_math_safe(
        "BAD_LATEX", "42",
        parse_fn=fake_parse, verify_fn=lambda a, b: True,
    )

    rows = {
        "p_mixed": {"id": "p_mixed", "prompt": "Q1"},
        "p_all_ok": {"id": "p_all_ok", "prompt": "Q2"},
        "p_all_bad": {"id": "p_all_bad", "prompt": "Q3"},
    }
    sampled = {
        "p_mixed": ["def f(): return 1\n```", "def f(): return 1\n```", "def f(): return 0"],
        "p_all_ok": ["def g(): return 1\n```"],
        "p_all_bad": ["def h(): return 0\n```"],
    }
    verdict_of = {
        ("p_mixed", "def f(): return 1\n```"): "passed",
        ("p_mixed", "def f(): return 0"): "wrong answer",
        ("p_all_ok", "def g(): return 1\n```"): "passed",
        ("p_all_bad", "def h(): return 0\n```"): "wrong answer",
    }
    pairs, stats = build_dpo_pairs.build_pairs_from_verdicts(rows, sampled, verdict_of, domain="kodcode")
    assert len(pairs) == 1
    assert pairs[0]["id"] == "p_mixed"
    assert stats["problems_mixed"] == 1
    assert stats["problems_all_right"] == 1
    assert stats["problems_all_wrong"] == 1
    assert stats["rejected_unfinished_share"] == 1.0


def test_train_grpo_helpers_targets_rewards_filter_and_tracker():
    gemma_names = ["model.language_model.layers.0.self_attn.q_proj", "model.vision_tower.proj"]
    smol_names = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.gate_proj"]
    assert train_grpo.resolve_lora_targets_from_names(gemma_names) == train_grpo.GEMMA_LORA_TARGETS
    assert train_grpo.resolve_lora_targets_from_names(smol_names) == train_grpo.LLAMA_LORA_TARGETS
    assert train_grpo.resolve_lora_targets_from_names(smol_names, requested="custom") == "custom"

    # Reward scoring (binary vs fractional)
    assert train_grpo.compute_code_reward_score("passed", 3, 3, mode="binary") == 1.0
    assert train_grpo.compute_code_reward_score("wrong answer", 2, 3, mode="binary") == 0.0
    assert train_grpo.compute_code_reward_score("syntax error", 0, 3, mode="fractional") == 0.0
    assert train_grpo.compute_code_reward_score("runtime error", 0, 0, mode="fractional") == 0.1
    assert abs(train_grpo.compute_code_reward_score("wrong answer", 2, 4, mode="fractional") - 0.3) < 1e-6
    assert train_grpo.compute_code_reward_score("passed", 4, 4, mode="fractional") == 1.0

    # Prompt filtering
    rows = [
        {"id": "a", "solve_rate": 0.05},
        {"id": "b", "solve_rate": 0.50},
        {"id": "c", "solve_rate": 0.95},
    ]
    filtered = train_grpo.filter_training_rows(rows, train_rows=0, min_solve_rate=0.15, max_solve_rate=0.85)
    assert [r["id"] for r in filtered] == ["b"]
    by_ids = train_grpo.filter_training_rows(rows, train_rows=0, prompt_ids=["a", "c"])
    assert {r["id"] for r in by_ids} == {"a", "c"}

    # Group metrics tracker: 3 groups of 4 (all-wrong, mixed, all-right)
    tracker = train_grpo.GRPOMetricsTracker(group_size=4)
    tracker.update([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    s = tracker.summary()
    assert s["total_groups"] == 3
    assert s["all_wrong_groups"] == 1
    assert s["signal_groups"] == 1
    assert s["all_correct_groups"] == 1
    assert abs(s["mean_reward"] - 0.5) < 1e-6


def test_ood_eval_helpers_and_humaneval_runner():
    assert ood_eval.extract_gsm8k_gold("Step 1... #### 1,234 ") == "1234"
    assert ood_eval.extract_mbpp_signature("import math\ndef area(r):\n    return math.pi*r*r") == "def area(r):"

    stub = "def double(x: int) -> int:\n    '''Return 2*x.'''\n"
    test_src = "def check(candidate):\n    assert candidate(3) == 6\n    assert candidate(-1) == -2\n"
    assert ood_eval.run_humaneval("def double(x):\n    return 2 * x\n", stub, test_src, "double", 5, 512 * 1024**2) == "passed"
    assert ood_eval.run_humaneval("return 2 * x\n", stub, test_src, "double", 5, 512 * 1024**2) == "passed"
    assert ood_eval.run_humaneval("def double(x):\n    return x + 1\n", stub, test_src, "double", 5, 512 * 1024**2) == "wrong answer"
    assert ood_eval.run_humaneval("def double(x)\n    return 2 * x", stub, test_src, "double", 5, 512 * 1024**2) == "syntax error"
    assert ood_eval.run_humaneval("def double(x):\n    while True: pass\n", stub, test_src, "double", 1, 512 * 1024**2) == "timeout"


def test_mine_active_prompts_selection():
    counts = {"p0": 0, "p1": 1, "p4": 4, "p8": 8}
    active, stats = mine_active_prompts.select_active_ids_from_counts(counts, n_samples=8)
    assert active == ["p1", "p4"]
    assert stats["all_wrong"] == 1 and stats["all_right"] == 1 and stats["active_count"] == 2


def test_stored_run_summaries_and_dpo_registry_parse_cleanly():
    summary_files = sorted((ROOT / "runs").rglob("summary.json"))
    assert len(summary_files) >= 12
    for sf in summary_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data, f"Empty summary JSON: {sf}"

    dpo_reg = json.loads((ROOT / "runs/dpo/reported_summary.json").read_text(encoding="utf-8"))
    for domain in ("math2", "kodcode"):
        assert set(dpo_reg["results"][domain]) == {"smollm2", "gemma-e2b", "gemma-e4b"}
