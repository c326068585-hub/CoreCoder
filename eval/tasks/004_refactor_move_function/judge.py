"""004 judge (hardened): AST/import-resolution checks instead of substring."""

import ast
import subprocess
import sys
from pathlib import Path


def judge(workdir: str) -> dict:
    root = Path(workdir)
    main_src = (root / "main.py").read_text(encoding="utf-8")
    utils_src = (root / "utils.py").read_text(encoding="utf-8")

    # format_price must live in utils.py, not main.py
    utils_has_def = any(
        isinstance(node, ast.FunctionDef) and node.name == "format_price"
        for node in ast.walk(ast.parse(utils_src))
    )
    main_has_def = any(
        isinstance(node, ast.FunctionDef) and node.name == "format_price"
        for node in ast.walk(ast.parse(main_src))
    )
    # main.py must import format_price from utils (AST-level import resolution)
    main_imports_utils = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "utils"
        and any(alias.name == "format_price" for alias in node.names)
        for node in ast.walk(ast.parse(main_src))
    )
    structure_ok = utils_has_def and not main_has_def and main_imports_utils

    run = subprocess.run(
        [sys.executable, "main.py"], cwd=workdir, capture_output=True, text=True
    )
    out_ok = run.returncode == 0 and "Apple: $1.50" in run.stdout

    passed = structure_ok and out_ok
    reason = "Function moved and imported from utils" if passed else (
        run.stderr or "structure check failed"
    )[:300]
    return {
        "passed": passed,
        "reason": reason,
        "failure_type": None if passed else "compatibility_or_structure_failure",
        "dimensions": {
            "functional_correctness": {
                "score": 100 if out_ok else 0,
                "reason": "script still prints Apple: $1.50",
            },
            "change_scope": {
                "score": 100 if structure_ok else 0,
                "reason": "AST-verified move + import",
            },
        },
    }
