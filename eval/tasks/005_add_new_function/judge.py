import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> tuple[bool, str]:
    file = Path(workdir) / "strutil.py"
    content = file.read_text()
    if "def reverse_words" not in content:
        return False, "reverse_words function not defined"

    result = subprocess.run(
        [sys.executable, str(file)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "world hello" in result.stdout.lower():
        return True, "reverse_words implemented correctly"
    return False, f"Expected 'world hello' in output, got: {result.stdout[:200]}"
