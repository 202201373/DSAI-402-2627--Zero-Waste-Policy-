"""FreshPrice prototype: store-manager dashboard for RL markdown pricing.

Run: docker run --rm -p 8501:8501 <image> demo   ->  http://localhost:8501
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freshprice.agents import PPOPricingPolicy  # noqa: E402
from freshprice.baselines import (  # noqa: E402
    NoDiscountPolicy, SellThroughPacingPolicy, StickerSchedulePolicy,
)
from freshprice.config import (  # noqa: E402
    CATEGORIES, CATEGORY_NAMES, OPEN_HOURS_PER_DAY, OPENING_HOUR, WEEKDAY_NAMES,
)
from freshprice.env import DISCOUNT_LEVELS, PerishablePricingEnv  # noqa: E402
from freshprice.evaluation import run_episode  # noqa: E402

st.set_page_config(page_title="FreshPrice", layout="wide")


@st.cache_resource
def load_agent():
    m = json.loads((ROOT / "models" / "manifest.json").read_text())
    return PPOPricingPolicy(ROOT / "models" / m["deployed"], name="RL agent")


agent = load_agent()
st.title("FreshPrice: when and how much to discount perishables")
st.caption("Prototype for supermarket managers. The RL agent sets an hourly discount for one "
           "batch of a perishable product, trading margin today against waste at expiry.")

tab_sim, tab_advise = st.tabs(["Simulate a batch", "Get a recommendation now"])

with tab_sim:
    c1, c2, c3, c4, c5 = st.columns(5)
    cat = c1.selectbox("Product", CATEGORY_NAMES, index=1)
    units = c2.slider("Units received", 10, 100, 60)
    day = c3.selectbox("Shelved on", WEEKDAY_NAMES, index=3)
    demand = c4.select_slider("Shopper traffic", ["very low", "low", "normal", "high"], "normal")
    seed = c5.number_input("Scenario seed", 0, 10_000, 7)
    mult = {"very low": 0.5, "low": 0.75, "normal": 1.0, "high": 1.4}[demand]
    k = CATEGORIES[cat]
    st.write(f"**{cat}**: price {k.price:.0f} EGP, cost {k.cost:.0f} EGP, disposal "
             f"{k.disposal:.0f} EGP per expired unit, shelf life {k.shelf_days} days.")

    env = PerishablePricingEnv()
    opts = {"category": cat, "initial_inventory": units,
            "start_day": WEEKDAY_NAMES.index(day), "demand_multiplier": mult}
    rows, disc, inv = [], {}, {}
    for pol in (NoDiscountPolicy(), StickerSchedulePolicy(), SellThroughPacingPolicy(), agent):
        m, steps = run_episode(pol, env, int(seed), opts, trace=True)
        rows.append({"policy": pol.name, "profit (EGP)": round(m["profit"], 1),
                     "revenue (EGP)": round(m["revenue"], 1), "sold": m["units_sold"],
                     "expired": m["expired"], "waste %": round(100 * m["waste_rate"], 1),
                     "price changes": m["price_changes"]})
        disc[pol.name] = pd.Series([100 * s["discount"] for s in steps])
        inv[pol.name] = pd.Series([units] + [s["inventory"] for s in steps])
    st.dataframe(pd.DataFrame(rows).set_index("policy"), use_container_width=True)
    g1, g2 = st.columns(2)
    g1.subheader("Discount % by open hour")
    g1.line_chart(pd.DataFrame(disc))
    g2.subheader("Units on shelf")
    g2.line_chart(pd.DataFrame(inv))
    st.caption("Same shoppers (random seed) for every policy. 15 open hours per day, 08:00-23:00.")

with tab_advise:
    st.write("Enter what the shelf looks like right now; the agent recommends this hour's discount.")
    a1, a2, a3 = st.columns(3)
    cat2 = a1.selectbox("Product ", CATEGORY_NAMES, index=1, key="c2")
    k2 = CATEGORIES[cat2]
    received = a1.number_input("Units received in this batch", 1, 100, 60)
    left = a1.number_input("Units still on shelf", 1, 100, 35)
    days_left = a2.slider("Selling days left (incl. today)", 1, k2.shelf_days, min(2, k2.shelf_days))
    clock = a2.slider("Current hour", OPENING_HOUR, OPENING_HOUR + OPEN_HOURS_PER_DAY - 1, 17)
    weekday = a2.selectbox("Today", WEEKDAY_NAMES, index=4)
    traffic = a3.select_slider("Traffic vs usual for this hour",
                               ["much lower", "lower", "usual", "higher", "much higher"], "usual")
    current = a3.select_slider("Current discount %", [int(100 * d) for d in DISCOUNT_LEVELS], 0)
    sold_last = a3.number_input("Units sold in the last hour", 0, 50, 3)

    hour = clock - OPENING_HOUR
    days_elapsed = k2.shelf_days - days_left
    t = days_elapsed * OPEN_HOURS_PER_DAY + hour
    env = PerishablePricingEnv()
    env.reset(seed=0, options={"category": cat2, "initial_inventory": int(received),
                               "start_day": (WEEKDAY_NAMES.index(weekday) - days_elapsed) % 7})
    env.t, env.inventory = t, int(min(left, received))
    env.discount, env.last_sold = current / 100, int(sold_last)
    env.traffic_index = {"much lower": 0.5, "lower": 0.75, "usual": 1.0, "higher": 1.3,
                         "much higher": 1.7}[traffic]
    obs = env._obs()
    probs = agent.action_probabilities(obs)
    best = int(np.argmax(probs))
    d = DISCOUNT_LEVELS[best]
    st.metric("Recommended discount this hour", f"{int(100 * d)}%",
              help="Greedy action of the trained PPO policy")
    st.write(f"New shelf price: **{k2.price * (1 - d):.2f} EGP** (regular {k2.price:.0f} EGP; "
             f"selling below {k2.cost:.0f} EGP cost starts when the discount exceeds "
             f"{100 * k2.break_even_discount:.0f}%). Open hours to expiry: {k2.shelf_hours - t}.")
    st.bar_chart(pd.DataFrame({"policy probability": probs},
                              index=[f"{int(100 * x)}%" for x in DISCOUNT_LEVELS]))
