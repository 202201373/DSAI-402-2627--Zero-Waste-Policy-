"""Default container command: load the saved agents and evaluate them on fixed test episodes.

No training happens here. All randomness comes from fixed seeds, so the printed
numbers are identical on every machine.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freshprice.agents import DQNPricingPolicy, PPOPricingPolicy  # noqa: E402
from freshprice.baselines import (  # noqa: E402
    BestStaticDiscountPolicy, NoDiscountPolicy, SellThroughPacingPolicy, StickerSchedulePolicy,
)
from freshprice.config import CATEGORIES, CATEGORY_NAMES, WEEKDAY_NAMES  # noqa: E402
from freshprice.env import PerishablePricingEnv  # noqa: E402
from freshprice.evaluation import run_episode, run_policy, summarize  # noqa: E402

TEST_SEED = 100_000
STRESS_SEED = 300_000
MODELS = ROOT / "models"


def line(char="=", n=96):
    print(char * n)


def fmt_row(name, s):
    return (f"{name:34s} {s['profit']:9.1f} ±{s['profit_std']:7.1f}  {100 * s['waste_rate']:6.1f}%"
            f"  {100 * s['sell_through']:6.1f}%  {100 * s['revenue_recovery']:6.1f}%"
            f"  {100 * s['avg_discount']:5.1f}%  {s['price_changes']:5.1f}")


HEADER = (f"{'Policy':34s} {'Profit/batch (EGP)':>19s}  {'Waste':>7s}  {'Sold':>7s}"
          f"  {'Rev.rec':>7s}  {'AvgDisc':>6s}  {'Chg':>5s}")


def paired_diff(a, b):
    d = np.array([x["profit"] for x in a]) - np.array([x["profit"] for x in b])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), 1.96 * se, float((d > 0).mean()), float((d < 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200, help="test episodes per category")
    ap.add_argument("--out", default=str(ROOT / "results" / "eval_results.json"))
    args = ap.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    t_start = time.time()

    manifest = json.loads((MODELS / "manifest.json").read_text())
    static = json.loads((MODELS / "static_discounts.json").read_text())
    n = args.episodes
    output = {"test_seed": TEST_SEED, "episodes_per_category": n, "manifest": manifest}

    line()
    print("FreshPrice | RL dynamic discounting for perishable groceries | evaluation on CPU")
    print(f"Test set: {n} batches x {len(CATEGORY_NAMES)} categories = {n * len(CATEGORY_NAMES)} "
          f"episodes, seeds {TEST_SEED}..{TEST_SEED + n - 1} (never used in training)")
    for c in CATEGORY_NAMES:
        k = CATEGORIES[c]
        print(f"  {c:8s} price {k.price:5.0f} EGP  cost {k.cost:5.0f}  disposal {k.disposal:4.0f}  "
              f"shelf life {k.shelf_days} days ({k.shelf_hours} open hours)")
    line()

    # ---------------------------------------------------------------- main table
    baselines = [NoDiscountPolicy(), StickerSchedulePolicy(), SellThroughPacingPolicy(),
                 BestStaticDiscountPolicy(static)]
    ppo_agents = [PPOPricingPolicy(MODELS / f, name=f"RL PPO seed {m['seed']}")
                  for f, m in manifest["agents"].items()
                  if m.get("algo", "ppo") == "ppo" and m["reward_mode"] == "profit"]
    dqn_agents = [DQNPricingPolicy(MODELS / f, name=f"RL DQN seed {m['seed']}")
                  for f, m in manifest["agents"].items()
                  if m.get("algo") == "dqn" and m["reward_mode"] == "profit"]
    agents = ppo_agents + dqn_agents
    raw = {}
    print("\n1) Test results, all categories (mean per batch; ± is std over episodes; Waste = mean batch waste %)\n")
    print(HEADER)
    line("-")
    summaries = {}
    for pol in baselines + agents:
        raw[pol.name] = run_policy(pol, CATEGORY_NAMES, n, TEST_SEED)
        summaries[pol.name] = summarize(raw[pol.name])
        print(fmt_row(pol.name, summaries[pol.name]))
    rl_names = [a.name for a in ppo_agents]
    seed_profits = np.array([summaries[k]["profit"] for k in rl_names])
    seed_waste = np.array([summaries[k]["waste_rate"] for k in rl_names])
    line("-")
    print(f"RL across {len(rl_names)} training seeds: profit {seed_profits.mean():.1f} ± "
          f"{seed_profits.std(ddof=1):.1f} EGP/batch, waste {100 * seed_waste.mean():.2f}% ± "
          f"{100 * seed_waste.std(ddof=1):.2f}%")
    output["overall"] = summaries
    output["rl_seed_mean_profit"] = float(seed_profits.mean())
    output["rl_seed_std_profit"] = float(seed_profits.std(ddof=1))

    deployed = PPOPricingPolicy(MODELS / manifest["deployed"], name="RL agent (deployed)")
    dep_name = f"RL PPO seed {manifest['agents'][manifest['deployed']]['seed']}"
    base_names = [b.name for b in baselines]
    best_base = max(base_names, key=lambda k: summaries[k]["profit"])
    mean, ci, win, loss = paired_diff(raw[dep_name], raw[best_base])
    print(f"\nDeployed agent ({manifest['deployed']}) vs best non-RL baseline ({best_base}):")
    print(f"  profit +{mean:.1f} EGP/batch (95% CI ±{ci:.1f}); RL better in {100 * win:.1f}% of "
          f"batches, worse in {100 * loss:.1f}%")
    waste_cut = summaries[best_base]["total_expired"] - summaries[dep_name]["total_expired"]
    dep_uw = 100 * summaries[dep_name]["unit_weighted_waste_rate"]
    base_uw = 100 * summaries[best_base]["unit_weighted_waste_rate"]
    stk_name = StickerSchedulePolicy.name
    stk_uw = 100 * summaries[stk_name]["unit_weighted_waste_rate"]
    print(f"  expired units: {summaries[dep_name]['total_expired']} vs "
          f"{summaries[best_base]['total_expired']} (of {summaries[dep_name]['total_units']} received)"
          f"  -> {waste_cut} fewer units thrown away")
    print(f"  unit-weighted waste: {dep_uw:.2f}% vs {base_uw:.2f}% ({best_base}) and {stk_uw:.2f}% (sticker); "
          f"mean batch waste: {100 * summaries[dep_name]['waste_rate']:.2f}%")
    output["deployed_vs_best_baseline"] = {"baseline": best_base, "profit_gain": mean, "ci95": ci,
                                           "win_rate": win, "loss_rate": loss}

    # ---------------------------------------------------------------- per category
    print("\n2) Per category: deployed RL agent vs baselines\n")
    output["per_category"] = {}
    for c in CATEGORY_NAMES:
        print(f"[{c}]")
        print(HEADER)
        output["per_category"][c] = {}
        for name in base_names + [dep_name]:
            s = summarize([r for r in raw[name] if r["category"] == c])
            output["per_category"][c][name] = s
            print(fmt_row(name, s))
        print()

    # ---------------------------------------------------------------- reward ablation
    abl = [PPOPricingPolicy(MODELS / f, name=f"PPO proposal-reward seed {m['seed']}")
           for f, m in manifest["agents"].items()
           if m["reward_mode"] == "proposal" and m.get("algo", "ppo") == "ppo"]
    if abl:
        print("3) Reward ablation: proposal reward (expired unit costs only the 20 EGP disposal)\n"
              "   vs full-profit reward (expired unit costs purchase price + disposal)\n")
        print(HEADER)
        ab = []
        for pol in abl:
            s = summarize(run_policy(pol, CATEGORY_NAMES, n, TEST_SEED))
            ab.append(s)
            print(fmt_row(pol.name, s))
        print(f"   proposal reward: profit {np.mean([s['profit'] for s in ab]):.1f}, waste "
              f"{100 * np.mean([s['waste_rate'] for s in ab]):.2f}%   |   full-profit reward: profit "
              f"{seed_profits.mean():.1f}, waste {100 * seed_waste.mean():.2f}%")
        output["ablation_proposal_reward"] = ab

    # ---------------------------------------------------------------- algorithm comparison
    if dqn_agents:
        print("\n3b) Algorithm comparison: DQN vs PPO\n")
        print(HEADER)
        dq = []
        for pol in dqn_agents:
            s_dqn = summaries[pol.name]
            dq.append(s_dqn)
            print(fmt_row(pol.name, s_dqn))
        dp = np.array([s["profit"] for s in dq])
        dqn_std = float(dp.std(ddof=1)) if len(dp) > 1 else None
        dqn_std_text = f"{dqn_std:.1f}" if dqn_std is not None else "N/A (one seed)"
        dw = np.array([s["waste_rate"] for s in dq])
        dc = np.array([s["price_changes"] for s in dq])
        pc = np.array([summaries[k]["price_changes"] for k in rl_names])
        print(f"   DQN: profit {dp.mean():.1f} ± {dqn_std_text}, waste {100 * dw.mean():.2f}%, "
              f"changes {dc.mean():.1f}   |   "
              f"PPO: profit {seed_profits.mean():.1f} ± {seed_profits.std(ddof=1):.1f}, "
              f"waste {100 * seed_waste.mean():.2f}%, changes {pc.mean():.1f}")
        output["algo_comparison_dqn"] = {"per_seed": dq, "mean_profit": float(dp.mean()),
                                         "std_profit": dqn_std,
                                         "mean_waste": float(dw.mean()),
                                         "mean_price_changes": float(dc.mean())}

    # ---------------------------------------------------------------- stress tests
    print("\n4) Robustness: conditions the agent did not see (or rarely saw) in training\n")
    scenarios = {
        "Sustained low demand (x0.5 shoppers)": {"demand_multiplier": 0.5},
        "Demand surge (x1.6 shoppers)": {"demand_multiplier": 1.6},
        "Over-ordered batch (100 units)": {"initial_inventory": 100},
        "Small batch (10 units)": {"initial_inventory": 10},
    }
    pacing = SellThroughPacingPolicy()
    sticker = StickerSchedulePolicy()
    output["stress"] = {}
    print(f"{'Scenario':34s} {'Policy':28s} {'Profit':>9s}  {'Waste':>7s}")
    line("-")
    for title, opts in scenarios.items():
        output["stress"][title] = {}
        for pol in (sticker, pacing, deployed):
            s = summarize(run_policy(pol, CATEGORY_NAMES, n // 2, STRESS_SEED, options=opts))
            output["stress"][title][pol.name] = s
            print(f"{title:34s} {pol.name:28s} {s['profit']:9.1f}  {100 * s['waste_rate']:6.1f}%")
        line("-")

    # ---------------------------------------------------------------- failure analysis
    print("\n5) Where the agent fails (deployed agent vs sell-through pacing rule, test set)\n")
    d = np.array([a["profit"] - b["profit"] for a, b in
                  zip(raw[dep_name], raw[SellThroughPacingPolicy.name])])
    worst = np.argsort(d)[:5]
    print(f"RL loses to the pacing rule in {int((d < 0).sum())} of {len(d)} batches. Worst five:")
    print(f"{'category':9s} {'units':>5s} {'demand x':>8s} {'RL profit':>10s} {'rule profit':>12s} "
          f"{'RL waste':>8s}")
    fails = []
    for i in worst:
        a, b = raw[dep_name][i], raw[SellThroughPacingPolicy.name][i]
        fails.append({"category": a["category"], "units": a["initial_inventory"],
                      "demand_multiplier": a["demand_multiplier"], "rl": a["profit"], "rule": b["profit"]})
        print(f"{a['category']:9s} {a['initial_inventory']:5d} {a['demand_multiplier']:8.2f} "
              f"{a['profit']:10.1f} {b['profit']:12.1f} {a['expired']:8d}")
    lowd = [r for r in raw[dep_name] if r["demand_multiplier"] < 0.75]
    print(f"Batches with weak demand (multiplier < 0.75): RL waste {100 * np.mean([r['waste_rate'] for r in lowd]):.1f}% "
          f"vs {100 * summaries[dep_name]['waste_rate']:.1f}% overall")
    output["failures"] = fails

    # ---------------------------------------------------------------- example + cost
    print("\n6) Example: 60 packs of meat shelved Thursday 08:00 (proposal numbers: 130/100/20 EGP)\n")
    env = PerishablePricingEnv()
    opts = {"category": "meat", "initial_inventory": 60, "start_day": 3, "demand_multiplier": 1.0}
    for pol in (sticker, deployed):
        m, steps = run_episode(pol, env, 7, opts, trace=True)
        plan = " ".join(f"{int(100 * s['discount']):d}" for s in steps)
        print(f"{pol.name:28s} profit {m['profit']:8.1f} EGP, sold {m['units_sold']}, expired "
              f"{m['expired']}\n    hourly discount %: {plan}")
    print("    (one number per open hour, 08:00-23:00, Thu -> Sat)")

    env = PerishablePricingEnv()
    obs, info = env.reset(seed=1)
    t0 = time.perf_counter()
    for _ in range(2000):
        deployed.act(obs, info)
    ms = (time.perf_counter() - t0) / 2000 * 1000
    n_params = sum(p.numel() for p in deployed.model.policy.parameters())
    print(f"\nInference cost: {ms:.3f} ms per pricing decision on one CPU thread, "
          f"{n_params:,} parameters")
    output["inference_ms_per_decision"] = ms

    elapsed = time.time() - t_start
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(output, indent=2, default=float))
    line()
    print(f"Evaluation finished in {elapsed:.0f} s. Full results written to {args.out}")
    line()


if __name__ == "__main__":
    main()
