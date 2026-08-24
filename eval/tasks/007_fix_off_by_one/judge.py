import subprocess
import sys


def judge(workdir: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, f"{workdir}/teams.py"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "first item: 0" in result.stdout and "length: 10" in result.stdout:
        return True, "Off-by-one fixed correctly"
    return False, f"Expected first=0, length=10. Got: {result.stdout[:200]}"
