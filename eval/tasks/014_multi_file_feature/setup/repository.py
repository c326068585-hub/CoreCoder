"""In-memory order repository."""

from models import Order, OrderStatus


class OrderRepository:
    def __init__(self, orders=None):
        self._orders = list(orders) if orders else []

    def add(self, order: Order) -> None:
        self._orders.append(order)

    def list_all(self):
        return list(self._orders)

    def get(self, order_id: int):
        for order in self._orders:
            if order.id == order_id:
                return order
        return None
