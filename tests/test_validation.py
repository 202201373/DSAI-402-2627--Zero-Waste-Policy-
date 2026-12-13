import json
from pathlib import Path

import pytest

from freshprice.agents import DQNPricingPolicy
from freshprice.config import CATEGORY_NAMES
from freshprice.evaluation import run_policy, summarize
from freshprice.validation import validate_assistant_inputs

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_validate_assistant_inputs_accepts_valid_state():
    assert validate_assistant_inputs("meat", received=60, left=35, days_left=2, clock=17) == []


def test_validate_assistant_inputs_rejects_invalid_combinations():
    # Remaining inventory greater than initial inventory
    errs = validate_assistant_inputs("meat", received=30, left=45, days_left=2, clock=17)
    assert any("cannot exceed initial batch size" in e for e in errs)

    # Unsupported category
    errs_cat = validate_assistant_inputs("dairy", received=30, left=10, days_left=2, clock=17)
    assert any("Unsupported product category" in e for e in errs_cat)

    # Selling days exceeding category shelf life (bakery max is 2 days)
    errs_days = validate_assistant_inputs("bakery", received=30, left=10, days_left=3, clock=17)
    assert any("Selling days left" in e for e in errs_days)

    # Invalid clock hour outside 08:00-22:00
    errs_hr = validate_assistant_inputs("meat", received=30, left=10, days_left=2, clock=23)
    assert any("Current hour" in e for e in errs_hr)


def test_summarize_includes_unit_weighted_waste_rate():
    sample_results = [
        {
            "profit": 100.0,
            "waste_rate": 0.1,
            "sell_through": 0.9,
            "revenue_recovery": 0.85,
            "avg_discount": 0.1,
            "price_changes": 2,
            "expired": 2,
            "initial_inventory": 20,
        },
        {
            "profit": 200.0,
            "waste_rate": 0.0,
            "sell_through": 1.0,
            "revenue_recovery": 0.95,
            "avg_discount": 0.05,
            "price_changes": 1,
            "expired": 0,
            "initial_inventory": 80,
        },
    ]
    s = summarize(sample_results)
    assert s["waste_rate"] == pytest.approx(0.05)
    assert s["unit_weighted_waste_rate"] == pytest.approx(2 / 100)


@pytest.mark.skipif(not (MODELS / "dqn_profit_seed0.zip").exists(), reason="no DQN model")
def test_dqn_agent_loads_and_runs_deterministically():
    dqn = DQNPricingPolicy(MODELS / "dqn_profit_seed0.zip", name="DQN Agent")
    a = run_policy(dqn, CATEGORY_NAMES, 2, 123)
    b = run_policy(dqn, CATEGORY_NAMES, 2, 123)
    assert a == b
