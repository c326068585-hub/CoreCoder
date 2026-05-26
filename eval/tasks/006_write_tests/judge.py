import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> tuple[bool, str]:
    test_file = Path(workdir) / "test_mathops.py"
    content = test_file.read_text()
    if "def test_" not in content:
        return False, "No test functions found"

    test_count = content.count("def test_")
    if test_count < 3:
        return False, f"Only {test_count} test(s), expected at least 3"

    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-v"],
        capture_output=True, text=True, cwd=workdir,
    )
    if result.returncode != 0:
        return False, f"Tests failed:\n{result.stdout[-600:]}"
    return True, f"All {test_count} tests pass"
