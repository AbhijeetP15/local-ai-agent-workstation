import pytest

from src.inventory import Inventory, OutOfStockError


def test_add_and_count():
    inv = Inventory()
    inv.add("apple", 3)
    inv.add("apple", 2)
    assert inv.count("apple") == 5


def test_remove_too_many_raises():
    inv = Inventory()
    inv.add("pear", 1)
    with pytest.raises(OutOfStockError):
        inv.remove("pear", 2)


def test_low_stock():
    inv = Inventory()
    inv.add("a", 1)
    inv.add("b", 10)
    assert inv.low_stock() == ["a"]
