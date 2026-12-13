"""Train a PPO pricing agent. Not run at demo time; the Docker image ships trained weights.

Example: python scripts/train.py --seed 0 --timesteps 600000
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freshprice.config import CATEGORY_NAMES  # noqa: E402
from freshprice.env import PerishablePricingEnv  # noqa: E402
from freshprice.evaluation import run_policy, summarize  # noqa: E402

VALIDATION_SEED = 20_000
REWARD_SCALE = 10.0


class ModelPolicy:
    def __init__(self, model):
        self.model = model

    def reset(self):
        pass

    def act(self, obs, info):
        return int(self.model.predict(obs, deterministic=True)[0])


class ValidationCallback(BaseCallback):
    """Every eval_freq steps: evaluate the greedy policy on fixed validation episodes."""

    def __init__(self, eval_freq, n_val, out_dir, tag):
        super().__init__()
        self.eval_freq = eval_freq
        self.n_val = n_val
        self.out_dir = out_dir
        self.tag = tag
        self.history = []
        self.best = -np.inf
        self.last = 0

    def _evaluate(self):
        res = run_policy(ModelPolicy(self.model), CATEGORY_NAMES, self.n_val, VALIDATION_SEED)
        s = summarize(res)
        row = {"timesteps": self.num_timesteps, "val_profit": s["profit"],
               "val_waste_rate": s["waste_rate"], "val_revenue_recovery": s["revenue_recovery"]}
        self.history.append(row)
        if s["profit"] > self.best:
            self.best = s["profit"]
            self.model.save(self.out_dir / f"{self.tag}.zip")
        print(f"[{self.tag}] {self.num_timesteps:>8d} steps  val profit {s['profit']:8.1f}  "
              f"waste {s['waste_rate']:.3f}", flush=True)

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps - self.last >= self.eval_freq:
            self.last = self.num_timesteps
            self._evaluate()
        return True


def make_env(rank, seed, reward_mode, log_dir, tag):
    def _init():
        env = PerishablePricingEnv(reward_mode=reward_mode, reward_scale=REWARD_SCALE)
        env = Monitor(env, str(log_dir / f"{tag}_env{rank}"), info_keywords=("profit", "expired"))
        env.reset(seed=seed * 1000 + rank)
        env.action_space.seed(seed * 1000 + rank)
        return env
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--reward-mode", default="profit", choices=["profit", "proposal"])
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--eval-freq", type=int, default=20_000)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--out", default="models")
    ap.add_argument("--logs", default="results/train_logs")
    ap.add_argument("--algorithm", default="ppo", choices=["ppo", "dqn"])
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    out_dir, log_dir = Path(args.out), Path(args.logs)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.algorithm}_{args.reward_mode}_seed{args.seed}"
    n_envs = 1 if args.algorithm == "dqn" else args.n_envs

    venv = DummyVecEnv([make_env(i, args.seed, args.reward_mode, log_dir, tag)
                        for i in range(n_envs)])
    if args.algorithm == "ppo":
        model = PPO(
            "MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0,
            learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10,
            gamma=0.995, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2,
            policy_kwargs={"net_arch": [128, 128]},
        )
    else:
        model = DQN(
            "MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0,
            learning_rate=1e-4, buffer_size=200_000, learning_starts=2_000,
            batch_size=64, gamma=0.995, gradient_steps=1,
            target_update_interval=1_000, train_freq=4,
            exploration_fraction=0.2, exploration_final_eps=0.02,
            policy_kwargs={"net_arch": [128, 128]},
        )
    cb = ValidationCallback(args.eval_freq, args.n_val, out_dir, tag)
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=cb)
    cb._evaluate()
    meta = {"tag": tag, "algo": args.algorithm, "algorithm": args.algorithm,
            "seed": args.seed, "reward_mode": args.reward_mode,
            "timesteps": args.timesteps, "train_seconds": time.time() - t0,
            "best_val_profit": cb.best, "history": cb.history}
    (log_dir / f"{tag}_history.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['train_seconds']:.0f}s, best val profit {cb.best:.1f}")


if __name__ == "__main__":
    main()
