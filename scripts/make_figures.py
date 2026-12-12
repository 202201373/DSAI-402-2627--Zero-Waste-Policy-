"""Training curves and result figures for the report and slides (results/figures/)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freshprice.agents import PPOPricingPolicy  # noqa: E402
from freshprice.baselines import SellThroughPacingPolicy, StickerSchedulePolicy  # noqa: E402
from freshprice.config import CATEGORY_NAMES  # noqa: E402
from freshprice.env import DISCOUNT_LEVELS, PerishablePricingEnv  # noqa: E402
from freshprice.evaluation import run_episode, run_policy, summarize  # noqa: E402

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / "results" / "train_logs"
COLORS = {"profit": "#1b7f5a", "proposal": "#c2571a"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})



def curves():
    val_seed, n_val = 20_000, 40
    base = {p.name: summarize(run_policy(p, CATEGORY_NAMES, n_val, val_seed))
            for p in (StickerSchedulePolicy(), SellThroughPacingPolicy())}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    runs = [("ppo_profit", "PPO, full-profit reward", COLORS["profit"]),
            ("ppo_proposal", "PPO, proposal reward (ablation)", COLORS["proposal"]),
            ("dqn_profit", "DQN, full-profit reward", "#5b4fc7")]
    for prefix, label, color in runs:
        hs = [json.loads(p.read_text()) for p in sorted(LOGS.glob(f"{prefix}_seed*_history.json"))]
        if not hs:
            continue
        df = [pd.DataFrame(h["history"]).drop_duplicates("timesteps").set_index("timesteps") for h in hs]
        steps = df[0].index
        for key, ax in (("val_profit", axes[0]), ("val_waste_rate", axes[1])):
            m = np.vstack([d[key].reindex(steps).interpolate().values for d in df])
            scale = 100 if "waste" in key else 1
            ax.plot(steps, scale * m.mean(0), color=color, label=f"{label} (mean of {len(hs)} seeds)")
            ax.fill_between(steps, scale * m.min(0), scale * m.max(0), color=color, alpha=0.2)
    styles = ["--", ":"]
    for (name, s), ls in zip(base.items(), styles):
        axes[0].axhline(s["profit"], color="gray", ls=ls, label=name)
        axes[1].axhline(100 * s["waste_rate"], color="gray", ls=ls, label=name)
    axes[0].set(xlabel="training steps", ylabel="validation profit per batch (EGP)",
                title="Profit during training")
    axes[1].set(xlabel="training steps", ylabel="validation waste (% of units)",
                title="Waste during training", ylim=(0, 40))
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=160)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for mode in ("profit", "proposal"):
        for i, f in enumerate(sorted(LOGS.glob(f"ppo_{mode}_seed*_env0.monitor.csv"))):
            d = pd.read_csv(f, skiprows=1)
            ax.plot(d["l"].cumsum() * 4, d["profit"].rolling(300).mean(), color=COLORS[mode],
                    alpha=0.8, lw=1, label=(f"{mode} reward" if i == 0 else None))
    ax.set(xlabel="training steps (4 parallel envs)", ylabel="episode profit (EGP), rolling mean 300",
           title="Training-episode profit (stochastic policy)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "training_episode_profit.png", dpi=160)


def results_bars():
    r = json.loads((ROOT / "results" / "eval_results.json").read_text())
    names = [k for k in r["overall"] if not k.startswith("RL PPO")]
    rl = [k for k in r["overall"] if k.startswith("RL PPO")]
    prof = [r["overall"][k]["profit"] for k in names] + [r["rl_seed_mean_profit"]]
    err = [0] * len(names) + [r["rl_seed_std_profit"]]
    waste = [100 * r["overall"][k]["waste_rate"] for k in names] + \
        [100 * np.mean([r["overall"][k]["waste_rate"] for k in rl])]
    short = {"No discount": "No\ndiscount", "Sticker schedule (30%/50%)": "Sticker\nschedule",
             "Sell-through pacing rule": "Pacing\nrule", "Best static discount (tuned)": "Best static\ndiscount"}
    labels = [short.get(n, n) for n in names] + ["RL agent\n(PPO, 3 seeds)"]
    colors = ["#9aa5b1"] * len(names) + ["#1b7f5a"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].bar(labels, prof, yerr=err, color=colors, capsize=4)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set(ylabel="profit per batch (EGP)", title="Test profit (600 batches)")
    axes[1].bar(labels, waste, color=colors)
    axes[1].set(ylabel="% of units expired", title="Test food waste")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "test_results.png", dpi=160)


def policy_map():
    m = json.loads((ROOT / "models" / "manifest.json").read_text())
    agent = PPOPricingPolicy(ROOT / "models" / m["deployed"])
    env = PerishablePricingEnv()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, cat in zip(axes, CATEGORY_NAMES):
        obs, info = env.reset(seed=0, options={"category": cat, "initial_inventory": 80,
                                               "start_day": 2, "demand_multiplier": 1.0})
        H = env.cat.shelf_hours
        stock = np.linspace(0.05, 1.0, 20)
        grid = np.zeros((len(stock), H))
        for t in range(H):
            for i, s in enumerate(stock):
                env.t = t
                env.inventory = max(1, int(round(s * env.initial_inventory)))
                env.last_sold = 2
                o = env._obs()
                grid[i, t] = 100 * DISCOUNT_LEVELS[agent.act(o, env._info())]
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="YlGn", vmin=0, vmax=70,
                       extent=[0, H, 5, 100])
        ax.set(title=f"{cat}", xlabel="open hours since shelving",
               ylabel="% of batch still on shelf")
    fig.suptitle("Discount chosen by the deployed agent (80-unit batch, Wednesday, normal traffic)", y=1.02)
    fig.colorbar(im, ax=axes, label="discount %")
    fig.savefig(FIG / "policy_map.png", dpi=160, bbox_inches="tight")


def example_episode():
    m = json.loads((ROOT / "models" / "manifest.json").read_text())
    agent = PPOPricingPolicy(ROOT / "models" / m["deployed"], name="RL agent")
    env = PerishablePricingEnv()
    opts = {"category": "meat", "initial_inventory": 60, "start_day": 3, "demand_multiplier": 1.0}
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for pol, c in ((StickerSchedulePolicy(), "#9aa5b1"), (SellThroughPacingPolicy(), "#5b7db1"),
                   (agent, "#1b7f5a")):
        met, steps = run_episode(pol, env, 7, opts, trace=True)
        t = [s["t"] for s in steps]
        axes[0].step(t, [100 * s["discount"] for s in steps], where="post", color=c,
                     label=f"{pol.name} (profit {met['profit']:.0f} EGP, expired {met['expired']})")
        axes[1].plot(t, [s["inventory"] for s in steps], color=c)
    axes[0].set(ylabel="discount %", title="Meat, 60 packs, shelved Thursday 08:00")
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel="packs on shelf", xlabel="open hours since shelving (15 per day)")
    for ax in axes:
        for d in (15, 30):
            ax.axvline(d, color="black", lw=0.5, ls=":")
    fig.tight_layout()
    fig.savefig(FIG / "example_episode.png", dpi=160)


if __name__ == "__main__":
    curves()
    results_bars()
    policy_map()
    example_episode()
    print("figures written to", FIG)
