import subprocess
import sys
from pathlib import Path


def score_result(passed: bool, reason: str, functional: float, test_quality: float) -> dict:
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {
                "score": functional,
                "reason": reason,
            },
            "test_quality": {
                "score": test_quality,
                "reason": "Based on test count and whether the suite passes",
            },
        },
    }


def judge(workdir: str) -> dict:
    test_file = Path(workdir) / "test_mathops.py"
    content = test_file.read_text()
    if "def test_" not in content:
        return score_result(False, "No test functions found", 0, 0)

    test_count = content.count("def test_")
    if test_count < 3:
        quality = test_count / 3 * 100
        return score_result(
            False,
            f"Only {test_count} test(s), expected at least 3",
            0,
            quality,
        )

    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-v"],
        capture_output=True, text=True, cwd=workdir,
    )
    if result.returncode != 0:
        return score_result(
            False,
            f"Tests failed:\n{result.stdout[-600:]}",
            0,
            50,
        )
    return score_result(
        True,
        f"All {test_count} tests pass",
        100,
        100,
    )
