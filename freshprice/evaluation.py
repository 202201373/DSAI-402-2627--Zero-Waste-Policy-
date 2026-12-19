"""Episode roll-outs and summary metrics shared by training, evaluation and the demo."""
import numpy as np

from freshprice.config import CATEGORY_NAMES
from freshprice.env import PerishablePricingEnv


def episode_metrics(info: dict, cat_price: float) -> dict:
    n = info["initial_inventory"]
    sold = info["units_sold"]
    return {
        "category": info["category"],
        "initial_inventory": n,
        "demand_multiplier": info["demand_multiplier"],
        "profit": info["profit"],
        "revenue": info["revenue"],
        "units_sold": sold,
        "expired": info["expired"],
        "waste_rate": info["expired"] / n,
        "sell_through": sold / n,
        "revenue_recovery": info["revenue"] / (cat_price * n),
        "avg_discount": info["discounted_units"] / sold if sold else 0.0,
        "price_changes": info["price_changes"],
    }


def run_episode(policy, env, seed, options=None, trace=False):
    obs, info = env.reset(seed=seed, options=options)
    policy.reset()
    steps = []
    done = False
    while not done:
        action = policy.act(obs, info)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if trace:
            steps.append({k: info[k] for k in
                          ("t", "hours_left", "discount", "price", "arrivals", "sold",
                           "inventory", "expired", "profit")})
    metrics = episode_metrics(info, env.cat.price)
    return (metrics, steps) if trace else metrics


def run_policy(policy, categories=None, n_episodes=100, seed=0, options=None, reward_mode="profit"):
    """Run n_episodes per category with seeds seed, seed+1, ... (same seeds for every policy)."""
    categories = categories or CATEGORY_NAMES
    env = PerishablePricingEnv(categories=categories, reward_mode=reward_mode)
    results = []
    for cat in categories:
        for i in range(n_episodes):
            opts = {"category": cat, **(options or {})}
            results.append(run_episode(policy, env, seed + i, opts))
    return results


def summarize(results, key_list=("profit", "waste_rate", "sell_through", "revenue_recovery",
                                 "avg_discount", "price_changes")):
    out = {"episodes": len(results)}
    for k in key_list:
        v = np.array([r[k] for r in results], dtype=float)
        out[k] = float(v.mean())
        out[k + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    out["total_expired"] = int(sum(r["expired"] for r in results))
    out["total_units"] = int(sum(r["initial_inventory"] for r in results))
    out["unit_weighted_waste_rate"] = (
        float(out["total_expired"] / out["total_units"]) if out["total_units"] else 0.0
    )
    return out
