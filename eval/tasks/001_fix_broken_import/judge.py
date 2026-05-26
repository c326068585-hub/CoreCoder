import subprocess
import sys


def judge(workdir: str) -> tuple[bool, str]:
    result = subprocess.run(
        [sys.executable, f"{workdir}/main.py"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed to run: {result.stderr[:200]}"
    if "Hello, World!" in result.stdout:
        return True, "Import fixed, script outputs 'Hello, World!'"
    return False, f"Unexpected output: {result.stdout[:100]}"
