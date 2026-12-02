"""In-memory inventory with stock tracking."""


class OutOfStockError(Exception):
    pass


class Inventory:
    def __init__(self) -> None:
        self._stock: dict[str, int] = {}

    def add(self, sku: str, quantity: int) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self._stock[sku] = self._stock.get(sku, 0) + quantity

    def remove(self, sku: str, quantity: int) -> None:
        available = self._stock.get(sku, 0)
        if quantity > available:
            raise OutOfStockError(f"only {available} of {sku} left")
        self._stock[sku] = available - quantity

    def count(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def low_stock(self, threshold: int = 5) -> list[str]:
        return sorted(sku for sku, qty in self._stock.items() if qty < threshold)
