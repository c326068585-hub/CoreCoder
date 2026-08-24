"""Order service: business logic on top of the repository."""

from repository import OrderRepository


class OrderService:
    def __init__(self, repository: OrderRepository):
        self._repository = repository

    def get_order(self, order_id: int):
        return self._repository.get(order_id)

    def total_amount(self) -> float:
        return sum(order.amount for order in self._repository.list_all())
