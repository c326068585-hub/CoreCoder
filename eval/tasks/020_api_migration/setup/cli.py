"""User CLI."""

import argparse

from formatters import format_user


def main():
    parser = argparse.ArgumentParser(description="User CLI")
    parser.add_argument("--name")
    parser.add_argument("--email")
    args = parser.parse_args()
    print(format_user(args.name, args.email))


if __name__ == "__main__":
    main()
