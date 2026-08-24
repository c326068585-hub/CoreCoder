import subprocess
import sys


def judge(workdir: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, f"{workdir}/config.py"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "Debug mode: ON" in result.stdout:
        return True, "Dict key fixed, debug mode ON"
    return False, f"Expected 'Debug mode: ON', got: {result.stdout[:200]}"
