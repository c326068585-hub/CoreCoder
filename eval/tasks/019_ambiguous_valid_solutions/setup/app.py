"""Minimal app that prints the resolved service endpoint."""

from server import get_endpoint


def main():
    print(get_endpoint())


if __name__ == "__main__":
    main()
