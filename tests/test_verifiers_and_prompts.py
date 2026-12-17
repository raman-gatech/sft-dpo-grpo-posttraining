"""Unit tests for shared prompt formatting, sandboxed code verifiers, and stored run summaries."""
import json
from pathlib import Path

import func_eval
import prompts

ROOT = Path(__file__).resolve().parents[1]


def test_math_prompt_and_completion_adds_boxed_answer():
    p = prompts.math_prompt("  What is 2 + 2?  ")
    assert "Problem: What is 2 + 2?" in p
    assert p.endswith("Solution:")

    c1 = prompts.math_completion("Solution: 2 + 2 = 4.", "4")
    assert "\\boxed{4}" in c1
    assert not c1.lstrip().startswith("Solution:")

    c2 = prompts.math_completion("We get $\\boxed{42}$.", "42")
    assert c2.count("\\boxed") == 1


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

    verdict, passed = func_eval.run_assert("def add(a, b):\n    return a - b\n", tests, 5, 512 * 1024 * 1024)
    assert verdict == "wrong answer" and passed == 0

    verdict, passed = func_eval.run_assert("def add(a, b)\n    return a + b", tests, 5, 512 * 1024 * 1024)
    assert verdict == "syntax error" and passed == 0

    verdict, passed = func_eval.run_assert("   ", tests, 5, 512 * 1024 * 1024)
    assert verdict == "no code" and passed == 0


def test_run_pytest_verdicts_and_timeout():
    test_src = "from solution import square\ndef test_sq():\n    assert square(4) == 16\n"
    verdict, _ = func_eval.run_pytest("def square(x):\n    return x * x\n", test_src, 10, 512 * 1024 * 1024)
    assert verdict == "passed"

    verdict, _ = func_eval.run_pytest("def square(x):\n    return x + 1\n", test_src, 10, 512 * 1024 * 1024)
    assert verdict == "wrong answer"

    verdict, _ = func_eval.run_pytest("def square(x):\n    while True: pass\n", test_src, 1, 512 * 1024 * 1024)
    assert verdict == "timeout"


def test_stored_run_summaries_parse_cleanly():
    summary_files = sorted((ROOT / "runs").rglob("summary.json"))
    assert len(summary_files) >= 12
    for sf in summary_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data, f"Empty summary JSON: {sf}"
