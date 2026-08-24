"""Application entry point: resolve config and run the report handler."""

import argparse
import os

from app.config import load_config
from app.handlers.report_handler import build_report


def parse_cli(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Config precedence app")
    parser.add_argument("--endpoint")
    parser.add_argument("--retries", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--cache-size", type=int)
    parser.add_argument("--log-level")
    args = parser.parse_args(argv)
    return {key: value for key, value in vars(args).items() if value is not None}


def main(argv=None):
    cli = parse_cli(argv)
    cfg = load_config(cli_overrides=cli, env=os.environ)
    report = build_report(cfg)
    print(report["endpoint"])
    print(f"retries={report['retries']} timeout={report['timeout']}")


if __name__ == "__main__":
    main()
