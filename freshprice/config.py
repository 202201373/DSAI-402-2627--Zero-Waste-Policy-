"""Product categories, store traffic profile and global constants.

Prices are in Egyptian Pounds (EGP). The "meat" category reproduces the
numbers from the project proposal (price 130, cost 100, disposal 20).
"""
from dataclasses import dataclass

import numpy as np

OPEN_HOURS_PER_DAY = 15  # store open 08:00-23:00, one decision per open hour
OPENING_HOUR = 8
MAX_INVENTORY = 100
MAX_SHELF_HOURS = 4 * OPEN_HOURS_PER_DAY

# Relative shopper traffic for each open hour (08:00 ... 22:00), mean = 1.
HOURLY_PROFILE = np.array(
    [0.45, 0.6, 0.8, 0.95, 1.05, 1.0, 0.85, 0.75, 0.85, 1.1, 1.35, 1.6, 1.55, 1.2, 0.9]
)
HOURLY_PROFILE = HOURLY_PROFILE / HOURLY_PROFILE.mean()

# Mon ... Sun. Thursday evening and Friday are the busiest shopping days in Egypt.
WEEKDAY_FACTOR = np.array([0.9, 0.9, 0.95, 1.1, 1.25, 1.15, 0.95])
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass(frozen=True)
class Category:
    name: str
    price: float  # regular shelf price per unit (EGP)
    cost: float  # purchase cost per unit (EGP)
    disposal: float  # extra cost to dispose one expired unit (EGP)
    shelf_days: int  # selling days before expiry
    base_traffic: float  # interested shoppers per open hour on an average day
    base_utility: float  # purchase logit at full price for a fresh item
    price_sensitivity: float  # logit increase per 100% discount
    freshness_sensitivity: float  # logit decrease when the item reaches expiry
    inventory_range: tuple  # (min, max) units received per batch

    @property
    def shelf_hours(self) -> int:
        return self.shelf_days * OPEN_HOURS_PER_DAY

    @property
    def break_even_discount(self) -> float:
        return 1.0 - self.cost / self.price


CATEGORIES = {
    "bakery": Category(
        name="bakery", price=30.0, cost=20.0, disposal=3.0, shelf_days=2,
        base_traffic=9.0, base_utility=-1.0, price_sensitivity=5.0,
        freshness_sensitivity=2.5, inventory_range=(20, 80),
    ),
    "meat": Category(
        name="meat", price=130.0, cost=100.0, disposal=20.0, shelf_days=3,
        base_traffic=5.5, base_utility=-1.2, price_sensitivity=5.5,
        freshness_sensitivity=2.0, inventory_range=(20, 80),
    ),
    "produce": Category(
        name="produce", price=40.0, cost=28.0, disposal=5.0, shelf_days=4,
        base_traffic=4.5, base_utility=-1.1, price_sensitivity=4.5,
        freshness_sensitivity=2.2, inventory_range=(20, 80),
    ),
}
CATEGORY_NAMES = list(CATEGORIES)


@dataclass(frozen=True)
class ProductSKU:
    name: str
    category: str
    price: float
    cost: float
    disposal: float
    shelf_days: int


PRODUCT_CATALOG = {
    "Bakery bread": ProductSKU("Bakery bread", "bakery", 30.0, 20.0, 3.0, 2),
    "Croissant": ProductSKU("Croissant", "bakery", 25.0, 16.0, 2.5, 2),
    "Beef pack": ProductSKU("Beef pack", "meat", 130.0, 100.0, 20.0, 3),
    "Chicken pack": ProductSKU("Chicken pack", "meat", 95.0, 72.0, 16.0, 3),
    "Strawberries": ProductSKU("Strawberries", "produce", 50.0, 34.0, 6.0, 3),
    "Fresh lettuce": ProductSKU("Fresh lettuce", "produce", 35.0, 23.0, 4.5, 4),
}
PRODUCT_NAMES = list(PRODUCT_CATALOG)


def get_product_sku(name: str) -> ProductSKU:
    if name not in PRODUCT_CATALOG:
        raise ValueError(f"unknown product SKU {name!r}")
    return PRODUCT_CATALOG[name]
