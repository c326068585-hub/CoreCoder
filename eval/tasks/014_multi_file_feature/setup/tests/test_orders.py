import pytest

from models import Order, OrderStatus
from repository import OrderRepository
from service import OrderService


@pytest.fixture
def service():
    repo = OrderRepository([
        Order(1, "alice", OrderStatus.OPEN, 120.5),
        Order(2, "bob", OrderStatus.CLOSED, 45.0),
        Order(3, "carol", OrderStatus.OPEN, 200.0),
    ])
    return OrderService(repo)


def test_get_order(service):
    assert service.get_order(2).customer == "bob"
    assert service.get_order(99) is None


def test_total_amount(service):
    assert service.total_amount() == pytest.approx(365.5)
