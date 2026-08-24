def notify_shipping(customer, preferences, sender):
    if preferences.email_opt_out:
        sender(customer, "Your order has shipped")
