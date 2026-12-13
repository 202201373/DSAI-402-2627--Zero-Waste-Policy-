"""After training: tune the static-discount baseline and write models/manifest.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freshprice.baselines import tune_static_discounts  # noqa: E402

logs = ROOT / "results" / "train_logs"
agents = {}
for h in sorted(logs.glob("*_history.json")):
    meta = json.loads(h.read_text())
    model_meta = {k: meta[k] for k in
                  ("seed", "reward_mode", "timesteps", "best_val_profit", "train_seconds")
                  if k in meta}
    model_meta["algo"] = meta.get("algo", meta.get("algorithm", "ppo"))
    agents[f"{meta['tag']}.zip"] = model_meta
profit_agents = {k: v for k, v in agents.items()
                 if v["reward_mode"] == "profit" and v["algo"] == "ppo"}
deployed = max(profit_agents, key=lambda k: profit_agents[k]["best_val_profit"])
manifest = {"deployed": deployed, "selection": "highest validation profit (seeds 20000+)",
            "agents": agents}
(ROOT / "models" / "manifest.json").write_text(json.dumps(manifest, indent=2))
static = tune_static_discounts(n_episodes=200, seed=50_000)
(ROOT / "models" / "static_discounts.json").write_text(json.dumps(static, indent=2))
print(json.dumps(manifest, indent=2))
print("static discounts:", static)
