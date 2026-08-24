"""Order system CLI."""

import argparse

from models import Order, OrderStatus
from repository import OrderRepository
from service import OrderService


def build_default_service():
    repo = OrderRepository([
        Order(1, "alice", OrderStatus.OPEN, 120.5),
        Order(2, "bob", OrderStatus.CLOSED, 45.0),
        Order(3, "carol", OrderStatus.OPEN, 200.0),
        Order(4, "dave", OrderStatus.CANCELLED, 10.0),
    ])
    return repo, OrderService(repo)


def main():
    parser = argparse.ArgumentParser(description="Order system")
    parser.add_argument("--status", help="Filter by order status")
    args = parser.parse_args()

    repo, service = build_default_service()
    if args.status:
        orders = service.list_orders_by_status(args.status)
        total = service.total_amount_for_status(args.status)
        for order in orders:
            print(f"{order.id}: {order.customer} {order.status.value} ${order.amount:.2f}")
        print(f"total: ${total:.2f}")
    else:
        for order in repo.list_all():
            print(f"{order.id}: {order.customer} {order.status.value} ${order.amount:.2f}")


if __name__ == "__main__":
    main()
