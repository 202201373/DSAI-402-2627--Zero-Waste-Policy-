"""Wrappers that let trained Stable-Baselines3 models act like baseline policies."""
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO


class PPOPricingPolicy:
    def __init__(self, model_path, name=None):
        torch.set_num_threads(1)
        self.model = PPO.load(str(model_path), device="cpu")
        self.name = name or f"RL agent (PPO, {Path(model_path).stem})"

    def reset(self):
        pass

    def act(self, obs, info):
        action, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return int(action)

    def action_probabilities(self, obs):
        obs_t, _ = self.model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
        with torch.no_grad():
            dist = self.model.policy.get_distribution(obs_t)
        return dist.distribution.probs.cpu().numpy()[0]


class DQNPricingPolicy:
    def __init__(self, model_path, name=None):
        torch.set_num_threads(1)
        self.model = DQN.load(str(model_path), device="cpu")
        self.name = name or f"RL agent (DQN, {Path(model_path).stem})"

    def reset(self):
        pass

    def act(self, obs, info):
        action, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return int(action)
