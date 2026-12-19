"""Input validation helpers for FreshPrice pricing recommendations."""
from typing import List

from freshprice.config import CATEGORIES, MAX_INVENTORY, OPEN_HOURS_PER_DAY, OPENING_HOUR


def validate_assistant_inputs(
    category: str,
    received: int,
    left: int,
    days_left: int,
    clock: int,
) -> List[str]:
    """Return a list of human-readable validation errors for AI Pricing Assistant inputs."""
    errors: List[str] = []
    if category not in CATEGORIES:
        errors.append(
            f"Unsupported product category {category!r}. Expected one of: {', '.join(CATEGORIES)}."
        )
        return errors

    cat = CATEGORIES[category]
    if received < 1 or received > MAX_INVENTORY:
        errors.append(f"Units received must be between 1 and {MAX_INVENTORY} (got {received}).")
    if left < 1 or left > MAX_INVENTORY:
        errors.append(f"Units still on shelf must be between 1 and {MAX_INVENTORY} (got {left}).")
    if left > received:
        errors.append(
            f"Remaining inventory ({left} units) cannot exceed initial batch size ({received} units)."
        )
    if days_left < 1 or days_left > cat.shelf_days:
        errors.append(
            f"Selling days left for {category} must be between 1 and {cat.shelf_days} (got {days_left})."
        )
    max_clock = OPENING_HOUR + OPEN_HOURS_PER_DAY - 1
    if clock < OPENING_HOUR or clock > max_clock:
        errors.append(
            f"Current hour must be between {OPENING_HOUR}:00 and {max_clock}:00 (got {clock}:00)."
        )

    if not errors:
        hour = clock - OPENING_HOUR
        days_elapsed = cat.shelf_days - days_left
        t = days_elapsed * OPEN_HOURS_PER_DAY + hour
        hours_left = cat.shelf_hours - t
        if hours_left <= 0:
            errors.append("Remaining shelf life must be at least 1 open hour.")

    return errors
