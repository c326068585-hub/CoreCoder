def final_total(prices, membership=None):
    subtotal = sum(prices)
    if membership == "gold":
        return round(subtotal - 10, 2)
    return round(subtotal, 2)
