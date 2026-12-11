import json
from pathlib import Path

import pytest

from freshprice.config import CATEGORY_NAMES
from freshprice.evaluation import run_policy, summarize

MODELS = Path(__file__).resolve().parents[1] / "models"
pytestmark = pytest.mark.skipif(not (MODELS / "manifest.json").exists(), reason="no trained models")


def deployed():
    from freshprice.agents import PPOPricingPolicy
    m = json.loads((MODELS / "manifest.json").read_text())
    return PPOPricingPolicy(MODELS / m["deployed"])


def test_agent_actions_are_valid_and_deterministic():
    a = run_policy(deployed(), CATEGORY_NAMES, 5, 123)
    b = run_policy(deployed(), CATEGORY_NAMES, 5, 123)
    assert a == b


def test_agent_beats_no_discount_and_sticker():
    from freshprice.baselines import NoDiscountPolicy, StickerSchedulePolicy
    rl = summarize(run_policy(deployed(), CATEGORY_NAMES, 20, 777))
    for p in (NoDiscountPolicy(), StickerSchedulePolicy()):
        s = summarize(run_policy(p, CATEGORY_NAMES, 20, 777))
        assert rl["profit"] > s["profit"]
        assert rl["waste_rate"] < s["waste_rate"]


def test_action_probabilities_sum_to_one():
    from freshprice.env import PerishablePricingEnv
    obs, _ = PerishablePricingEnv().reset(seed=0)
    p = deployed().action_probabilities(obs)
    assert p.sum() == pytest.approx(1.0, abs=1e-5)
