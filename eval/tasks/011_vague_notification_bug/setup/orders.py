from notifications import notify_shipping


def ship_order(customer, preferences, sender):
    notify_shipping(customer, preferences, sender)
    return "shipped"
