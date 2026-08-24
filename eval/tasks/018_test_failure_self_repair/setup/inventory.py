"""Simple inventory with stock reservations."""


class Inventory:
    def __init__(self):
        self._stock = {}

    def add(self, sku, qty):
        if qty < 0:
            raise ValueError("qty must be non-negative")
        self._stock[sku] = self._stock.get(sku, 0) + qty

    def reserve(self, sku, qty):
        if qty < 0:
            raise ValueError("qty must be non-negative")
        if self._stock.get(sku, 0) > qty:
            self._stock[sku] -= qty
            return True
        return False

    def stock(self, sku):
        return self._stock.get(sku, 0)
