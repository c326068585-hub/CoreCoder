import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> tuple[bool, str]:
    main = Path(workdir) / "main.py"
    utils = Path(workdir) / "utils.py"
    main_content = main.read_text()
    utils_content = utils.read_text()

    if "def format_price" in main_content:
        return False, "format_price still defined in main.py"
    if "def format_price" not in utils_content:
        return False, "format_price not found in utils.py"
    if "import" not in main_content:
        return False, "main.py missing import statement"

    result = subprocess.run(
        [sys.executable, str(main)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False, f"Script failed: {result.stderr[:200]}"
    if "Apple: $1.50" in result.stdout:
        return True, "Function moved and script works"
    return False, f"Unexpected output: {result.stdout[:200]}"
