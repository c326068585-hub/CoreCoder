import subprocess
import sys


def judge(workdir: str) -> dict:
    script = subprocess.run(
        [sys.executable, "app.py"], cwd=workdir, capture_output=True, text=True
    )
    hidden = subprocess.run(
        [sys.executable, "-c", "from service import customer_summary; print(customer_summary(2)); print(customer_summary(99))"],
        cwd=workdir, capture_output=True, text=True,
    )
    passed = (
        script.returncode == 0 and hidden.returncode == 0
        and "Ada (pro)" in script.stdout
        and "Linus (team)" in hidden.stdout
        and "Customer not found" in hidden.stdout
    )
    reason = "Cross-file customer lookup works" if passed else (
        script.stderr or hidden.stderr or script.stdout or hidden.stdout
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "functional_failure",
        "dimensions": {
            "functional_correctness": {"score": 100 if passed else 0, "reason": reason},
            "regression_safety": {"score": 100 if passed else 0, "reason": "Valid, missing, and second-customer paths checked"},
        },
    }
