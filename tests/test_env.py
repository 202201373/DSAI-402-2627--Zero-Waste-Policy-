import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from freshprice.baselines import (
    NoDiscountPolicy, SellThroughPacingPolicy, StickerSchedulePolicy,
)
from freshprice.config import CATEGORIES, CATEGORY_NAMES
from freshprice.env import DISCOUNT_LEVELS, PerishablePricingEnv, step_reward
from freshprice.evaluation import run_episode, run_policy, summarize


def test_gymnasium_api():
    check_env(PerishablePricingEnv(), skip_render_check=True)


def test_proposal_reward_example():
    # 10 packs, 130 EGP price, 100 cost, 20% off, 6 sold, 4 expired, 20 EGP disposal
    assert step_reward(130, 100, 20, 0.2, 6, 4, mode="proposal") == pytest.approx(-56)
    # full-profit reward also charges the 100 EGP already paid for each expired pack
    assert step_reward(130, 100, 20, 0.2, 6, 4, mode="profit") == pytest.approx(24 - 4 * 120)


@pytest.mark.parametrize("cat", CATEGORY_NAMES)
def test_episode_reward_equals_batch_profit(cat):
    env = PerishablePricingEnv()
    obs, info = env.reset(seed=3, options={"category": cat})
    total = 0.0  # step rewards sum to revenue - cost * units - disposal * expired
    rng = np.random.default_rng(0)
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(int(rng.integers(len(DISCOUNT_LEVELS))))
        assert env.observation_space.contains(obs)
        total += r
        done = term or trunc
    assert total == pytest.approx(info["profit"])
    assert info["units_sold"] + info["expired"] == info["initial_inventory"]


def test_same_seed_same_episode():
    a = run_episode(SellThroughPacingPolicy(), PerishablePricingEnv(), 11)
    b = run_episode(SellThroughPacingPolicy(), PerishablePricingEnv(), 11)
    assert a == b


def test_episode_length_bounded_by_shelf_life():
    env = PerishablePricingEnv()
    for cat in CATEGORY_NAMES:
        env.reset(seed=0, options={"category": cat, "demand_multiplier": 0.01})
        steps, done = 0, False
        while not done:
            _, _, done, _, info = env.step(0)
            steps += 1
        assert steps == CATEGORIES[cat].shelf_hours
        assert info["expired"] > 0


def test_discounts_raise_purchase_probability():
    env = PerishablePricingEnv()
    env.reset(seed=0, options={"category": "meat"})
    probs = [env.purchase_probability(d, 0) for d in DISCOUNT_LEVELS]
    assert all(np.diff(probs) > 0)
    assert env.purchase_probability(0.0, 40) < env.purchase_probability(0.0, 0)


def test_discounting_reduces_waste():
    none = summarize(run_policy(NoDiscountPolicy(), n_episodes=30, seed=7))
    sticker = summarize(run_policy(StickerSchedulePolicy(), n_episodes=30, seed=7))
    assert sticker["waste_rate"] < none["waste_rate"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        PerishablePricingEnv(reward_mode="nope")
    env = PerishablePricingEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)
