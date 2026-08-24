import pytest

from inventory import Inventory


def test_add_and_stock():
    inv = Inventory()
    inv.add("A", 5)
    inv.add("A", 3)
    assert inv.stock("A") == 8


def test_reserve_partial():
    inv = Inventory()
    inv.add("A", 10)
    assert inv.reserve("A", 4) is True
    assert inv.stock("A") == 6


def test_reserve_exact_stock():
    inv = Inventory()
    inv.add("A", 5)
    assert inv.reserve("A", 5) is True
    assert inv.stock("A") == 0


def test_reserve_over_stock_fails():
    inv = Inventory()
    inv.add("A", 5)
    assert inv.reserve("A", 6) is False
    assert inv.stock("A") == 5


def test_negative_qty_rejected():
    inv = Inventory()
    with pytest.raises(ValueError):
        inv.add("A", -1)
    with pytest.raises(ValueError):
        inv.reserve("A", -1)
