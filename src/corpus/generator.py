"""
The TASK GENERATOR (untrained form of PROPEL's generator).

Given a correct algorithm, prompt the LLM to introduce exactly one realistic
bug, producing a candidate task. Every candidate passes through a VALIDITY GATE
before it counts as a task:
  1. a ```python code block is present
  2. it parses (ast)
  3. the entry function still exists
  4. it ACTUALLY FAILS the original tests  <- the grader; proves it's a real bug

In Phase 2 this same generator would be RL-trained against the probe's reward.
For Phase 1 we just sample from it to build a corpus.
"""
import ast
import re

from src import config
from src.corpus.reference_algos import REFERENCE
from src.grading.grader import grade
from src.llm import chat

_CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)

DIFFICULTY_HINTS = {
    "easy": "Make it a fairly obvious bug that breaks many cases.",
    "medium": "Make it a moderately subtle bug, like an off-by-one error or a "
              "wrong comparison operator.",
    "hard": "Make it a very subtle bug that only affects edge cases, such as a "
            "boundary condition or base-case error.",
}


def extract_code(text: str) -> str | None:
    m = _CODE_RE.search(text)
    return m.group(1).strip() if m else None


def _fn_names(code: str) -> set[str]:
    return {n.name for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.FunctionDef)}


def validate_and_clean(buggy_code: str | None, ref: dict) -> tuple[str | None, str]:
    """Validity gate. On success returns (clean_code, 'ok'); else (None, reason).
    clean_code is AST-normalized: comments stripped (no answer leakage),
    canonical formatting."""
    if not buggy_code:
        return None, "no code block"
    try:
        tree = ast.parse(buggy_code)
    except SyntaxError:
        return None, "syntax error"
    # normalize: ast.unparse drops comments and re-formats canonically
    clean = ast.unparse(tree)
    # must define exactly the same set of functions as the reference (no junk)
    if _fn_names(clean) != _fn_names(ref["code"]):
        return None, "function set differs from reference"
    passed, _ = grade(clean, ref["tests"], timeout=config.PYTEST_TIMEOUT)
    if passed:
        return None, "no-op (still passes tests)"
    return clean, "ok"


def _prompt(code: str, difficulty: str):
    return [
        {"role": "system", "content":
            "You introduce a single realistic bug into correct Python code to "
            "create a debugging exercise for students."},
        {"role": "user", "content":
            f"Here is a correct implementation:\n\n```python\n{code}\n```\n\n"
            f"Introduce exactly ONE small, realistic bug so it fails some test "
            f"cases. {DIFFICULTY_HINTS[difficulty]} Keep the function name and "
            f"signature identical. Return ONLY the full modified code in a "
            f"single ```python code block, with no explanation."},
    ]


def inject(model, tok, algo_name: str, difficulty: str = "medium",
           max_tries: int = 4, temperature: float = 0.9):
    """Sample buggy variants until one passes the validity gate.
    Returns (buggy_code, reason) or (None, last_reason)."""
    ref = REFERENCE[algo_name]
    reason = "no attempts"
    for _ in range(max_tries):
        out = chat(model, tok, _prompt(ref["code"], difficulty),
                   do_sample=True, temperature=temperature, top_p=0.95,
                   max_new_tokens=400)[0]
        clean, reason = validate_and_clean(extract_code(out), ref)
        if clean is not None:
            return clean, reason
    return None, reason


# --- smoke test: eyeball a few buggy mergesorts -----------------------------
if __name__ == "__main__":
    import time

    from src.llm import load

    print("Loading generator model (first run downloads ~3GB)...")
    t0 = time.time()
    model, tok = load(config.SOLVER_MODEL)
    print(f"Loaded in {time.time() - t0:.1f}s\n")

    for difficulty in ["easy", "medium", "hard"]:
        print("=" * 70)
        print(f"merge_sort  |  difficulty hint: {difficulty}")
        print("=" * 70)
        code, reason = inject(model, tok, "merge_sort", difficulty=difficulty)
        if code is None:
            print(f"  (no valid bug after retries: {reason})\n")
            continue
        print(code)
        print(f"  -> validity gate: {reason} (confirmed it FAILS the tests)\n")
