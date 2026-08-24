from datetime import date


def format_currency(value):
    return f"${value:,.2f}"


def format_date(value):
    if not isinstance(value, date):
        raise TypeError("value must be a date")
    return value.isoformat()


def build_report(name, amount, created):
    return f"{name}: {format_currency(amount)} on {format_date(created)}"
