"""
The objective oracle: does candidate code pass the test suite?

grade() writes the candidate solution + tests into a throwaway temp dir and
runs pytest in a subprocess with a hard timeout. Returns (passed, detail).

The timeout is the safety net: a buggy sort can infinite-loop, so we cap
wall-clock time and treat a hang as a failure. We use sys.executable so the
subprocess uses THIS venv's interpreter (and its installed pytest).
"""
import subprocess
import sys
import tempfile
from pathlib import Path


def grade(candidate_code: str, tests: str, timeout: int = 10) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "solution.py").write_text(candidate_code)
        (d / "test_solution.py").write_text(tests)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "test_solution.py"],
                cwd=d,
                capture_output=True,
                text=True,
                timeout=timeout,
                env={"PYTHONPATH": str(d), "PATH": __import__("os").environ.get("PATH", "")},
            )
            passed = proc.returncode == 0
            detail = (proc.stdout + proc.stderr).strip().splitlines()
            tail = detail[-1] if detail else ""
            return passed, tail
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"


# --- self-test: prove the grader discriminates correct from broken ----------
if __name__ == "__main__":
    from src.corpus.reference_algos import REFERENCE

    print("Self-test: correct code should PASS, broken code should FAIL.\n")
    all_ok = True
    for name, ref in REFERENCE.items():
        ok, detail = grade(ref["code"], ref["tests"])
        flag = "PASS" if ok else "FAIL"
        print(f"  {name:14s} correct -> {flag:4s} | {detail}")
        all_ok = all_ok and ok

    # one deliberately broken case: identity 'sort' that doesn't sort
    broken = "def merge_sort(arr):\n    return arr\n"
    ok, detail = grade(broken, REFERENCE["merge_sort"]["tests"])
    print(f"\n  merge_sort     BROKEN  -> {'PASS' if ok else 'FAIL':4s} | {detail}")
    all_ok = all_ok and (not ok)

    print("\nGrader works correctly." if all_ok
          else "\nSOMETHING IS WRONG with the grader.")
