"""Gymnasium environment for hourly markdown pricing of one perishable batch."""
from typing import Optional
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from freshprice.config import (
    CATEGORIES, CATEGORY_NAMES, HOURLY_PROFILE, MAX_INVENTORY, MAX_SHELF_HOURS,
    OPEN_HOURS_PER_DAY, WEEKDAY_FACTOR, Category, get_product_sku,
)

DISCOUNT_LEVELS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
REWARD_MODES = ("profit", "proposal")
OBS_DIM = 11 + len(CATEGORY_NAMES)


def step_reward(price, cost, disposal, discount, sold, expired, mode="profit"):
    """Reward in EGP for one decision step (expired > 0 only on the final step)."""
    selling_price = price * (1.0 - discount)
    loss_per_expired = disposal if mode == "proposal" else cost + disposal
    return (selling_price - cost) * sold - loss_per_expired * expired


class PerishablePricingEnv(gym.Env):
    """One episode = one batch of a perishable product from shelving to expiry.

    Every open store hour the agent picks a discount level. Shoppers arrive
    (Poisson, depending on hour, weekday and an unobserved demand level) and
    each buys with a probability that rises with the discount and falls as the
    product ages. Units left at expiry are thrown away.

    reward_mode="profit"   r_t = (p_t - c) * sold_t, and at expiry -(c + w) * expired
                           (sums exactly to the batch profit, since an expired unit
                           loses its purchase cost c plus disposal cost w)
    reward_mode="proposal" r_t = (p_t - c) * sold_t, and at expiry -w * expired
                           (the simplified reward from the original proposal)
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        categories=None,
        reward_mode: str = "profit",
        demand_sigma: float = 0.25,
        reward_scale: Optional[float] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        self.categories = list(categories or CATEGORY_NAMES)
        for c in self.categories:
            if c not in CATEGORIES:
                raise ValueError(f"unknown category {c!r}")
        self.reward_mode = reward_mode
        self.demand_sigma = demand_sigma
        self.reward_scale = reward_scale
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(DISCOUNT_LEVELS))
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.cat: Category = CATEGORIES[self.categories[0]]

    # ------------------------------------------------------------------ helpers
    def _expected_arrivals(self, t: int) -> float:
        hour = t % OPEN_HOURS_PER_DAY
        day = (self.start_day + t // OPEN_HOURS_PER_DAY) % 7
        return self.cat.base_traffic * HOURLY_PROFILE[hour] * WEEKDAY_FACTOR[day]

    def purchase_probability(self, discount: float, t: int) -> float:
        age = t / self.cat.shelf_hours
        logit = (self.cat.base_utility + self.cat.price_sensitivity * discount
                 - self.cat.freshness_sensitivity * age)
        return float(1.0 / (1.0 + np.exp(-logit)))

    def _obs(self) -> np.ndarray:
        cat = self.cat
        t = self.t
        hour = t % OPEN_HOURS_PER_DAY
        day = (self.start_day + t // OPEN_HOURS_PER_DAY) % 7
        hours_left = cat.shelf_hours - t
        angle = 2 * np.pi * hour / OPEN_HOURS_PER_DAY
        one_hot = [1.0 if c == cat.name else 0.0 for c in CATEGORY_NAMES]
        obs = np.array([
            self.inventory / MAX_INVENTORY,
            self.inventory / self.initial_inventory,
            hours_left / MAX_SHELF_HOURS,
            hours_left / cat.shelf_hours,
            np.sin(angle),
            np.cos(angle),
            WEEKDAY_FACTOR[day] - 1.0,
            min(self.traffic_index, 3.0) / 3.0,
            min(self.last_sold, 20) / 20.0,
            self.discount,
            cat.break_even_discount,
            *one_hot,
        ], dtype=np.float32)
        return np.clip(obs, -1.0, 1.0)

    def _info(self) -> dict:
        return {
            "category": self.cat.name,
            "t": self.t,
            "hours_left": self.cat.shelf_hours - self.t,
            "inventory": self.inventory,
            "initial_inventory": self.initial_inventory,
            "start_day": self.start_day,
            "demand_multiplier": self.demand_multiplier,
            "revenue": self.revenue,
            "units_sold": self.units_sold,
            "expired": self.expired,
            "profit": self.profit,
            "price_changes": self.price_changes,
            "discounted_units": self.discounted_units,
        }

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        name = options.get("category") or self.categories[rng.integers(len(self.categories))]
        base_cat = CATEGORIES[name]
        sku_name = options.get("sku")
        if sku_name:
            sku = get_product_sku(sku_name)
            self.cat = replace(
                base_cat,
                price=sku.price,
                cost=sku.cost,
                disposal=sku.disposal,
                shelf_days=sku.shelf_days,
            )
        else:
            self.cat = base_cat
        lo, hi = self.cat.inventory_range
        inv = options.get("initial_inventory")
        self.initial_inventory = int(inv if inv is not None else rng.integers(lo, hi + 1))
        day = options.get("start_day")
        self.start_day = int(day if day is not None else rng.integers(7))
        mult = options.get("demand_multiplier")
        if mult is None:
            mult = float(rng.lognormal(0.0, self.demand_sigma)) if self.demand_sigma > 0 else 1.0
        self.demand_multiplier = float(mult)
        self.inventory = self.initial_inventory
        self.t = 0
        self.discount = 0.0
        self.traffic_index = 1.0
        self.last_sold = 0
        self.revenue = 0.0
        self.units_sold = 0
        self.expired = 0
        self.price_changes = 0
        self.discounted_units = 0.0
        self.profit = -self.cat.cost * self.initial_inventory
        return self._obs(), self._info()

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")
        cat = self.cat
        new_discount = float(DISCOUNT_LEVELS[action])
        if self.t > 0 and new_discount != self.discount:
            self.price_changes += 1
        self.discount = new_discount
        price = cat.price * (1.0 - self.discount)

        expected = self._expected_arrivals(self.t)
        arrivals = int(self.np_random.poisson(expected * self.demand_multiplier))
        p_buy = self.purchase_probability(self.discount, self.t)
        demand = int(self.np_random.binomial(arrivals, p_buy)) if arrivals > 0 else 0
        sold = min(demand, self.inventory)

        self.inventory -= sold
        self.units_sold += sold
        self.revenue += price * sold
        self.profit += price * sold
        self.discounted_units += sold * self.discount
        self.last_sold = sold
        ratio = arrivals / max(expected, 1e-6)
        self.traffic_index = 0.7 * self.traffic_index + 0.3 * ratio
        self.t += 1

        terminated = False
        if self.inventory == 0:
            terminated = True
        elif self.t >= cat.shelf_hours:
            terminated = True
            self.expired = self.inventory
            self.profit -= cat.disposal * self.expired
        reward = step_reward(cat.price, cat.cost, cat.disposal, self.discount, sold,
                             self.expired, self.reward_mode)

        info = self._info()
        info.update({"price": price, "sold": sold, "demand": demand, "arrivals": arrivals,
                     "discount": self.discount, "reward_egp": reward})
        if self.reward_scale:
            reward = reward / (self.reward_scale * cat.price)
        return self._obs(), float(reward), terminated, False, info

    def render(self):
        return (f"[{self.cat.name}] t={self.t}/{self.cat.shelf_hours} inv={self.inventory} "
                f"discount={self.discount:.0%} profit={self.profit:.1f} EGP")
