"""Pricing with bulk discounts."""

BULK_TIERS = [(100, 0.15), (50, 0.10), (10, 0.05)]


def unit_price(base: float, quantity: int) -> float:
    for minimum, discount in BULK_TIERS:
        if quantity >= minimum:
            return round(base * (1 - discount), 2)
    return base


def order_total(base: float, quantity: int) -> float:
    return round(unit_price(base, quantity) * quantity, 2)
