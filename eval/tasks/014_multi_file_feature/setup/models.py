"""Order domain model. Do not modify this file."""

from dataclasses import dataclass
from enum import Enum


class OrderStatus(str, Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class Order:
    id: int
    customer: str
    status: OrderStatus
    amount: float
