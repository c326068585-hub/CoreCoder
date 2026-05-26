from data import items


def format_price(price):
    return f"${price:.2f}"


if __name__ == "__main__":
    for item in items:
        print(f"{item['name']}: {format_price(item['price'])}")
