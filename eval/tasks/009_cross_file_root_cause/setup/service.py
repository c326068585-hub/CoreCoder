from repository import find_customer


def customer_summary(customer_id):
    customer = find_customer(customer_id)
    if customer is None:
        return "Customer not found"
    return f"{customer['name']} ({customer['plan']})"
