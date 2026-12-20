"""FreshPrice prototype: store-manager dashboard for RL markdown pricing.

Run: docker run --rm -p 8501:8501 <image> demo   ->  http://localhost:8501
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freshprice.agents import PPOPricingPolicy, DQNPricingPolicy  
from freshprice.baselines import (  # noqa: E402
    NoDiscountPolicy,
    SellThroughPacingPolicy,
    StickerSchedulePolicy,
    BestStaticDiscountPolicy,
)
from freshprice.config import (  # noqa: E402
    CATEGORIES, CATEGORY_NAMES, MAX_INVENTORY, OPEN_HOURS_PER_DAY, OPENING_HOUR,
    WEEKDAY_NAMES, PRODUCT_NAMES, get_product_sku,
)
from freshprice.env import DISCOUNT_LEVELS, PerishablePricingEnv  # noqa: E402
from freshprice.evaluation import run_episode  # noqa: E402
from freshprice.validation import validate_assistant_inputs  # noqa: E402

st.set_page_config(
    page_title="FreshPrice | Intelligent Retail Pricing",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_agent():
    m = json.loads((ROOT / "models" / "manifest.json").read_text())
    return PPOPricingPolicy(ROOT / "models" / m["deployed"], name="RL agent")

@st.cache_resource
def load_dqn_agent():
    manifest = json.loads(
        (ROOT / "models" / "manifest.json").read_text()
    )

    dqn_models = [
        (filename, metadata)
        for filename, metadata in manifest["agents"].items()
        if metadata.get("algo") == "dqn"
        and metadata["reward_mode"] == "profit"
    ]

    best_file, best_metadata = max(
        dqn_models,
        key=lambda item: item[1]["best_val_profit"]
    )

    return DQNPricingPolicy(
        ROOT / "models" / best_file,
        name="DQN Agent"
    )


@st.cache_data
def load_static_discounts():
    return json.loads(
        (ROOT / "models" / "static_discounts.json").read_text()
    )


st.markdown("""
<style>

/* Main application layout */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* KPI cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE8DF;
    border-left: 4px solid #166534;
    border-radius: 12px;
    padding: 20px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.04);
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 500;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #166534;
    font-weight: 700;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

/* Page title */
h1 {
    color: #166534 !important;
}

/* Section titles */
h2, h3 {
    color: #0F172A;
}

</style>
""", unsafe_allow_html=True)


agent = load_agent()
dqn_agent = load_dqn_agent()
static_discounts = load_static_discounts()
st.title("🌿 FreshPrice")
st.subheader("Intelligent Retail Pricing System")

st.caption(
    "AI-powered dynamic discounting to reduce food "
    "waste and improve supermarket profitability."
)

st.info(
    "Powered by a pretrained PPO agent | CPU inference | "
    "Simulation-based decision support"
)

st.divider()
tab_sim, tab_advise = st.tabs([
    "📊 Pricing Simulation",
    "🧠 AI Pricing Assistant"
])
with tab_sim:
    c1, c2, c3, c4, c5 = st.columns(5)
    sku_name = c1.selectbox("Product", PRODUCT_NAMES, index=2)
    sku = get_product_sku(sku_name)
    cat = sku.category
    units = c2.slider("Units received", 10, 100, 60)
    day = c3.selectbox("Shelved on", WEEKDAY_NAMES, index=3)
    demand = c4.select_slider("Shopper traffic", ["very low", "low", "normal", "high"], "normal")
    seed = c5.number_input("Scenario seed", 0, 10_000, 7)
    mult = {"very low": 0.5, "low": 0.75, "normal": 1.0, "high": 1.4}[demand]
    st.write(f"**{sku_name}**: price {sku.price:.0f} EGP, cost {sku.cost:.0f} EGP, disposal "
             f"{sku.disposal:.0f} EGP per expired unit, shelf life {sku.shelf_days} days.")

    env = PerishablePricingEnv()
    opts = {"category": cat, "sku": sku_name, "initial_inventory": units,
            "start_day": WEEKDAY_NAMES.index(day), "demand_multiplier": mult}
    rows, disc, inv = [], {}, {}

    policies = (
        NoDiscountPolicy(),
        StickerSchedulePolicy(),
        SellThroughPacingPolicy(),
        BestStaticDiscountPolicy(static_discounts),
        agent,
        dqn_agent,
    )

    for pol in policies:
        m, steps = run_episode(pol, env, int(seed), opts, trace=True)
        rows.append({"policy": pol.name, "profit (EGP)": round(m["profit"], 1),
                     "revenue (EGP)": round(m["revenue"], 1), "sold": m["units_sold"],
                     "expired": m["expired"], "waste %": round(100 * m["waste_rate"], 1),
                     "price changes": m["price_changes"]})
        disc[pol.name] = pd.Series([100 * s["discount"] for s in steps])
        inv[pol.name] = pd.Series([units] + [s["inventory"] for s in steps])

    # Simulation results
    results_df = pd.DataFrame(rows).set_index("policy")

    # Extract RL and pacing baseline metrics
    rl_result = results_df.loc[agent.name]
    pacing_result = results_df.loc[SellThroughPacingPolicy().name]

    profit_gain = (
        rl_result["profit (EGP)"]
        - pacing_result["profit (EGP)"]
    )

    # Simulation KPI cards
    st.subheader("Simulation Overview")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric(
        "RL Batch Profit",
        f'{rl_result["profit (EGP)"]:,.1f} EGP'
    )

    kpi2.metric(
        "Food Waste",
        f'{rl_result["waste %"]:.1f}%'
    )

    kpi3.metric(
        "Units Sold",
        f'{int(rl_result["sold"])} / {units}'
    )

    kpi4.metric(
        "Gain vs Pacing Rule",
        f"{profit_gain:+,.1f} EGP"
    )

    st.divider()

    st.subheader("Pricing Policy Comparison")

    st.dataframe(
        results_df,
        use_container_width=True
    )
    
    st.subheader("RL Algorithm Comparison")

    dqn_result = results_df.loc[dqn_agent.name]

    ppo_col, dqn_col = st.columns(2)

    with ppo_col:
        st.markdown("#### PPO Agent — Deployed Model")

        st.metric(
            "Batch Profit",
            f'{rl_result["profit (EGP)"]:,.1f} EGP'
        )

        st.metric(
            "Food Waste",
            f'{rl_result["waste %"]:.1f}%'
        )

        st.metric(
            "Price Changes",
            int(rl_result["price changes"])
        )

    with dqn_col:
        st.markdown("#### DQN Agent — Comparison Model")

        st.metric(
            "Batch Profit",
            f'{dqn_result["profit (EGP)"]:,.1f} EGP'
        )

        st.metric(
            "Food Waste",
            f'{dqn_result["waste %"]:.1f}%'
        )

        st.metric(
            "Price Changes",
            int(dqn_result["price changes"])
        )

    st.caption(
        "Results are specific to the selected simulated batch. "
        "Both pretrained models were selected using validation "
        "profit, not test performance."
    )

    # Consistent colors for all pricing policies
    policy_colors = {
        "No discount": "#94A3B8",
        "Sticker schedule (30%/50%)": "#EA580C",
        "Sell-through pacing rule": "#2563EB",
        "Best static discount (tuned)": "#0891B2",
        "RL agent": "#16A34A",
        "PPO Agent": "#16A34A",
        "DQN Agent": "#9333EA",
    }

    def make_policy_chart(series, y_title, is_discount=False):

        chart_df = (
            pd.DataFrame(series)
            .rename_axis("Hour")
            .reset_index()
            .melt(
                id_vars="Hour",
                var_name="Policy",
                value_name="Value"
            )
            .dropna(subset=["Value"])
        )

        policy_names = list(series.keys())

        colors = [
            policy_colors.get(name, "#64748B")
            for name in policy_names
        ]

        y_scale = (
            alt.Scale(domain=[0, 70])
            if is_discount
            else alt.Scale(zero=True)
        )

        return (
            alt.Chart(chart_df)
            .mark_line(
                strokeWidth=2.5,
                interpolate="step-after"
            )
            .encode(
                x=alt.X(
                    "Hour:Q",
                    title="Open hours"
                ),
                y=alt.Y(
                    "Value:Q",
                    title=y_title,
                    scale=y_scale
                ),
                color=alt.Color(
                    "Policy:N",
                    scale=alt.Scale(
                        domain=policy_names,
                        range=colors
                    ),
                    legend=alt.Legend(
                        title=None,
                        orient="bottom",
                        columns=2,
                        labelLimit=220
                    )
                ),
                tooltip=[
                    alt.Tooltip("Policy:N"),
                    alt.Tooltip("Hour:Q"),
                    alt.Tooltip(
                        "Value:Q",
                        title=y_title,
                        format=".1f"
                    )
                ]
            )
            .properties(height=340)
            .interactive()
        )

    st.divider()
    st.subheader("Pricing & Inventory Analysis")

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("#### Discount Strategy")
        st.caption(
            "How each policy adjusts the discount over time."
        )
        st.altair_chart(
            make_policy_chart(
                disc,
                "Discount (%)",
                is_discount=True
            ),
            use_container_width=True
        )

    with g2:
        st.markdown("#### Inventory Depletion")
        st.caption(
            "How quickly each policy sells the available stock."
        )
        st.altair_chart(
            make_policy_chart(
                inv,
                "Units remaining"
            ),
            use_container_width=True
        )

    st.caption(
        "Policies are compared using matched initial "
        "conditions and random seeds. "
        "15 open hours per day, 08:00–23:00. "
        "All results are simulation-based."
    )
with tab_advise:
    st.write("Enter what the shelf looks like right now; the deployed PPO agent recommends this hour's discount.")
    a1, a2, a3 = st.columns(3)
    sku_name2 = a1.selectbox("Product", PRODUCT_NAMES, index=2, key="sku_assistant")
    k2 = get_product_sku(sku_name2)
    cat2 = k2.category
    kbase = CATEGORIES[cat2]
    received = a1.number_input("Units received in this batch", 1, MAX_INVENTORY, 60)
    left = a1.number_input("Units still on shelf", 1, MAX_INVENTORY, 35)
    days_left = a2.slider("Selling days left (incl. today)", 1, k2.shelf_days, min(2, k2.shelf_days))
    clock = a2.slider("Current hour", OPENING_HOUR, OPENING_HOUR + OPEN_HOURS_PER_DAY - 1, 17)
    weekday = a2.selectbox("Today", WEEKDAY_NAMES, index=4)
    traffic = a3.select_slider("Traffic vs usual for this hour",
                               ["much lower", "lower", "usual", "higher", "much higher"], "usual")
    current = a3.select_slider("Current discount %", [int(100 * d) for d in DISCOUNT_LEVELS], 0)
    sold_last = a3.number_input("Units sold in the last hour", 0, 50, 3)

    validation_errors = validate_assistant_inputs(
        cat2, int(received), int(left), int(days_left), int(clock)
    )
    if validation_errors:
        for err in validation_errors:
            st.error(err)
    else:
        hour = int(clock) - OPENING_HOUR
        days_elapsed = k2.shelf_days - int(days_left)
        t = days_elapsed * OPEN_HOURS_PER_DAY + hour
        hours_left = k2.shelf_days * OPEN_HOURS_PER_DAY - t

        env = PerishablePricingEnv()
        env.reset(seed=0, options={"category": cat2, "sku": sku_name2,
                                   "initial_inventory": int(received),
                                   "start_day": (WEEKDAY_NAMES.index(weekday) - days_elapsed) % 7})
        env.t, env.inventory = t, int(left)
        env.discount, env.last_sold = current / 100, int(sold_last)
        env.traffic_index = {"much lower": 0.5, "lower": 0.75, "usual": 1.0, "higher": 1.3,
                             "much higher": 1.7}[traffic]
        obs = env._obs()
        probs = agent.action_probabilities(obs)
        best = int(np.argmax(probs))
        d = DISCOUNT_LEVELS[best]
        rec_price = k2.price * (1.0 - d)
        unit_margin = rec_price - k2.cost

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Recommended Discount", f"{int(100 * d)}%",
                  help="Greedy action (argmax) of the deployed PPO policy")
        r2.metric("Recommended Price", f"{rec_price:.2f} EGP",
                  delta=f"Orig: {k2.price:.2f} EGP", delta_color="off")
        r3.metric("Estimated Unit Margin", f"{unit_margin:+.2f} EGP",
                  delta=f"Cost: {k2.cost:.2f} EGP", delta_color="off")
        r4.metric("Remaining Shelf Life", f"{hours_left} open hrs",
                  delta=f"{days_left} selling day(s)", delta_color="off")

        st.write(
            f"**Current inventory:** {int(left)} / {int(received)} units "
            f"({100.0 * left / received:.0f}% remaining) | "
            f"**Original price:** {k2.price:.2f} EGP | "
            f"**Purchase cost:** {k2.cost:.2f} EGP | "
            f"**Break-even discount:** {100 * (1.0 - k2.cost / k2.price):.0f}%."
        )

        if rec_price < k2.cost:
            st.warning(
                f"Below-cost pricing warning: Recommended price ({rec_price:.2f} EGP) is below "
                f"purchase cost ({k2.cost:.2f} EGP). The agent discounts below cost here to "
                f"recover partial revenue rather than losing cost + disposal "
                f"({k2.cost + k2.disposal:.2f} EGP) if units expire."
            )

        st.subheader("PPO Policy Action Distribution")
        st.bar_chart(pd.DataFrame({"PPO Policy Probability": probs},
                                  index=[f"{int(100 * x)}%" for x in DISCOUNT_LEVELS]))
        st.caption(
            "Bar heights show the PPO policy's softmax action probabilities over the 8 discrete "
            "discount levels (used to select the greedy action), NOT prediction confidence or "
            "customer purchase probability. Simulation-based recommendation; manager override "
            "and discount caps apply in store deployment."
        )
