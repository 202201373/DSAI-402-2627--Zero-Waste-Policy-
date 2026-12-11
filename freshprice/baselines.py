"""Non-RL pricing policies used as baselines.

Each policy maps (observation, info) to an action index in DISCOUNT_LEVELS.
"""
import numpy as np

from freshprice.config import CATEGORY_NAMES
from freshprice.env import DISCOUNT_LEVELS


def _level(discount: float) -> int:
    return int(np.argmin(np.abs(DISCOUNT_LEVELS - discount)))


class NoDiscountPolicy:
    """Never discount; whatever is left at expiry is thrown away."""

    name = "No discount"

    def reset(self):
        pass

    def act(self, obs, info):
        return 0


class StickerSchedulePolicy:
    """Common supermarket practice: fixed markdown stickers near expiry.

    30% off during the last selling day, 50% off in the final 5 open hours.
    """

    name = "Sticker schedule (30%/50%)"

    def __init__(self, last_day_hours=15, final_hours=5, day_discount=0.3, final_discount=0.5):
        self.last_day_hours = last_day_hours
        self.final_hours = final_hours
        self.day_discount = day_discount
        self.final_discount = final_discount

    def reset(self):
        pass

    def act(self, obs, info):
        hours_left = info["hours_left"]
        if hours_left <= self.final_hours:
            return _level(self.final_discount)
        if hours_left <= self.last_day_hours:
            return _level(self.day_discount)
        return 0


class SellThroughPacingPolicy:
    """Inventory-aware rule: keep remaining stock on a linear sell-through path.

    If the share of stock left is above the share of shelf life left (plus a
    tolerance), raise the discount one level; if well below, lower it.
    """

    name = "Sell-through pacing rule"

    def __init__(self, tolerance=0.1, step=1):
        self.tolerance = tolerance
        self.step = step
        self.level = 0

    def reset(self):
        self.level = 0

    def act(self, obs, info):
        stock_left = info["inventory"] / info["initial_inventory"]
        life_left = obs[3]
        if stock_left > life_left + self.tolerance:
            self.level = min(self.level + self.step, len(DISCOUNT_LEVELS) - 1)
        elif stock_left < life_left - self.tolerance:
            self.level = max(self.level - self.step, 0)
        return self.level


class BestStaticDiscountPolicy:
    """One constant discount per category, chosen by grid search on validation episodes."""

    name = "Best static discount (tuned)"

    def __init__(self, discount_by_category: dict):
        self.discount_by_category = discount_by_category

    def reset(self):
        pass

    def act(self, obs, info):
        return _level(self.discount_by_category[info["category"]])


def tune_static_discounts(n_episodes=100, seed=50_000):
    """Grid-search the constant discount that maximizes mean profit per category."""
    from freshprice.evaluation import run_policy

    best = {}
    for cat in CATEGORY_NAMES:
        scores = {}
        for d in DISCOUNT_LEVELS:
            pol = BestStaticDiscountPolicy({cat: float(d)})
            res = run_policy(pol, [cat], n_episodes, seed)
            scores[float(d)] = float(np.mean([r["profit"] for r in res]))
        best[cat] = max(scores, key=scores.get)
    return best
