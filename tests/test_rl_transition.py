"""Tests for the RL interaction cycle and state transitions."""

import numpy as np
import pytest

from freshprice.config import CATEGORIES
from freshprice.env import PerishablePricingEnv


def test_reset_returns_valid_initial_state():
    env = PerishablePricingEnv()

    obs, info = env.reset(
        seed=42,
        options={
            "category": "meat",
            "initial_inventory": 50,
        },
    )

    assert obs.shape == (14,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["inventory"] == 50
    assert info["t"] == 0
    assert obs[0] == pytest.approx(0.5)
    assert obs[1] == pytest.approx(1.0)
    assert obs[3] == pytest.approx(1.0)
    assert obs[9] == pytest.approx(0.0)


def test_action_updates_next_state_and_reward():
    env = PerishablePricingEnv()

    state, before = env.reset(
        seed=42,
        options={
            "category": "meat",
            "initial_inventory": 50,
        },
    )

    next_state, reward, terminated, truncated, info = env.step(2)

    sold = info["sold"]
    expected_inventory = before["inventory"] - sold

    assert info["discount"] == pytest.approx(0.2)
    assert info["price"] == pytest.approx(104.0)
    assert info["inventory"] == expected_inventory
    assert info["t"] == before["t"] + 1

    assert next_state[0] == pytest.approx(expected_inventory / 100)
    assert next_state[1] == pytest.approx(expected_inventory / 50)
    assert next_state[3] == pytest.approx(44 / 45)
    assert next_state[8] == pytest.approx(min(sold, 20) / 20)
    assert next_state[9] == pytest.approx(0.2)

    assert reward == pytest.approx(4.0 * sold)
    assert env.observation_space.contains(next_state)
    assert not truncated
    assert terminated == (expected_inventory == 0)


def test_expiry_transition_applies_terminal_penalty():
    env = PerishablePricingEnv()

    env.reset(
        seed=42,
        options={
            "category": "bakery",
            "initial_inventory": 20,
            "demand_multiplier": 0.0,
        },
    )

    shelf_hours = CATEGORIES["bakery"].shelf_hours

    for step in range(shelf_hours):
        obs, reward, terminated, truncated, info = env.step(0)

        assert not truncated
        assert info["sold"] == 0

        if step < shelf_hours - 1:
            assert not terminated
            assert reward == pytest.approx(0.0)
        else:
            assert terminated
            assert info["expired"] == 20
            assert info["hours_left"] == 0
            assert reward == pytest.approx(-460.0)
            assert obs[3] == pytest.approx(0.0)


def test_reset_clears_previous_episode():
    env = PerishablePricingEnv()

    env.reset(seed=42)
    env.step(7)

    obs, info = env.reset(
        seed=43,
        options={"initial_inventory": 40},
    )

    assert info["t"] == 0
    assert info["inventory"] == 40
    assert info["units_sold"] == 0
    assert info["expired"] == 0
    assert info["revenue"] == 0
    assert obs[9] == pytest.approx(0.0)
