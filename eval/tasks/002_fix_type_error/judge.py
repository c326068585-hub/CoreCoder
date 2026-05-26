import subprocess
import sys


def judge(workdir: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, f"{workdir}/calc.py"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "Result: 8" in result.stdout:
        return True, "Type error fixed, outputs 8"
    return False, f"Expected 'Result: 8', got: {result.stdout[:100]}"
