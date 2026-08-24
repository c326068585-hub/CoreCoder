import subprocess
import sys


def judge(workdir: str) -> dict:
    code = (
        "from checkout import checkout; "
        "print(checkout([120,80],'gold')); "
        "print(checkout([50],'gold')); "
        "print(checkout([120,80],None))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=workdir, capture_output=True, text=True
    )
    values = run.stdout.strip().splitlines()
    passed = run.returncode == 0 and values == ["180.0", "45.0", "200"]
    reason = "Percentage discount and non-member behavior are correct" if passed else (
        run.stderr or f"Unexpected totals: {values}"
    )[:300]
    return {
        "passed": passed, "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {"score": 100 if passed else 0, "reason": reason},
            "regression_safety": {"score": 100 if passed else 0, "reason": "Gold and non-member cases checked"},
        },
    }
