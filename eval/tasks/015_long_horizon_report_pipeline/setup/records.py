"""Record parsing and validation. Keep this public API stable."""


def parse_record(line: str):
    """Parse one 'category,amount' line into (category, float) or None.

    Invalid lines (wrong arity, non-numeric or negative amount, empty
    category, blank line) return None.
    """
    line = line.strip()
    if not line:
        return None
    parts = line.split(",")
    if len(parts) != 2:
        return None
    category = parts[0].strip()
    if not category:
        return None
    try:
        amount = float(parts[1].strip())
    except ValueError:
        return None
    if amount < 0:
        return None
    return (category, amount)


def load_records(text: str):
    """Parse a whole text input, dropping invalid lines."""
    records = []
    for line in text.splitlines():
        parsed = parse_record(line)
        if parsed is not None:
            records.append(parsed)
    return records
