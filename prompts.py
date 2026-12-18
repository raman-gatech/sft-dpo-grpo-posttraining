"""Prompt and answer formats shared by SFT, DPO, GRPO and evaluation.

Every method must build prompts with these functions, so the SFT model, the DPO pairs,
the GRPO reward and the checkers all see the same text.
"""
import re

SEED = 7643

# Cutoff marker when a base or few-shot model starts generating a second math problem
NEXT_PROBLEM = "\n\n\nSolve the following"

# CodeContests language id for Python 3 (0 unknown, 1 Python 2, 2 C++, 3 Python 3, 4 Java)
PYTHON3 = 3

MATH_PROMPT = (
    "Solve the following math problem. Show your reasoning, "
    "then put the final answer in \\boxed{{}}.\n\n"
    "Problem: {problem}\n\n"
    "Solution:"
)

CODE_PROMPT = (
    "Write a Python 3 program that solves the following competitive programming problem. "
    "Read the input from standard input and print the answer to standard output.\n\n"
    "{description}\n\n"
    "Python 3 solution:\n```python\n"
)

# Function-style problems (AceCode-87K, KodCode-V1): the tests call a named function, no stdin
FUNC_PROMPT = (
    "Write a Python 3 function that solves the following problem. "
    "Use exactly the function name and arguments that the problem or signature gives.\n\n"
    "{description}\n\n"
    "Python 3 solution:\n```python\n"
)

# Leading "## Solution." / "Solution:" / "【Solution】" headers in OpenR1 reference solutions
SOLUTION_HEADER = re.compile(
    r"^\s*(?:#+\s*)?(?:【\s*Solution\s*】|Solution\s*(?:[.:：]|\n))\s*",
    re.IGNORECASE,
)


def math_prompt(problem):
    return MATH_PROMPT.format(problem=problem.strip())


def math_completion(solution, answer):
    """Reference solution, ending in a boxed answer the checker can parse."""
    text = solution.strip()
    # Some solutions stack two headers ("## Solution" then "Solution:")
    for _ in range(3):
        text = SOLUTION_HEADER.sub("", text, count=1)
    if "\\boxed" not in text:
        text += f"\n\nThe final answer is $\\boxed{{{answer}}}$."
    return " " + text


def code_prompt(description):
    return CODE_PROMPT.format(description=description.strip())


def func_prompt(description):
    return FUNC_PROMPT.format(description=description.strip())


# Worked examples for base models: Gemma base often writes code with no indentation at all
# when it sees none (SFT'd models do not), so base-model runs can put these before the problem
FUNC_SHOTS = [
    (
        "Write a function `count_vowels(text)` that returns how many vowels (a, e, i, o, u) "
        "the string `text` contains, ignoring case.",
        "def count_vowels(text):\n    count = 0\n    for ch in text.lower():\n"
        "        if ch in \"aeiou\":\n            count += 1\n    return count",
    ),
    (
        "Write a function `second_largest(nums)` that returns the second largest distinct value "
        "in the list `nums`, or None if there is none.",
        "def second_largest(nums):\n    values = sorted(set(nums))\n    if len(values) < 2:\n"
        "        return None\n    return values[-2]",
    ),
]


def func_fewshot_prefix(shots=2):
    """The first `shots` worked examples, each in the same format as func_prompt."""
    return "".join(func_prompt(d) + code_completion(c) + "\n\n" for d, c in FUNC_SHOTS[:shots])


def code_completion(code):
    return code.strip() + "\n```"


def extract_code(completion):
    """The program a model wrote: everything before the closing fence."""
    return completion.split("```", 1)[0]


def strip_next_problem(completion):
    """Drop anything after a model starts hallucinating a follow-up math problem."""
    return completion.split(NEXT_PROBLEM, 1)[0]
