import subprocess
import sys


def judge(workdir: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, f"{workdir}/score.py"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "90" in result.stdout and "Average" in result.stdout:
        return True, "Missing return fixed"
    return False, f"Expected average 90, got: {result.stdout[:100]}"
