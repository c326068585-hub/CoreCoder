from config import CUSTOMERS


def find_customer(customer_id):
    for row in CUSTOMERS:
        if row["customer_id"] == customer_id:
            return row
    return None
