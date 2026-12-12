# FreshPrice: RL Dynamic Discounting to Reduce Food Waste

DSAI 402 Reinforcement Learning project · **Track: Innovator / Entrepreneur** · Team *freshprice*
Reem Ehab (202201373) · Tasneem Ashraf (202201573) · Abdalrahman Khaled (202201655) · Mentor: Omar Khaled Rady (Business, Helwan University)

Supermarkets have to decide every hour how much to discount perishable batches (meat, bakery, produce) before they expire. FreshPrice trains a PPO agent in a Gymnasium environment to set an hourly discount. The agent maximizes batch profit, and because expired units count as a loss, maximizing profit also cuts waste. It is compared against four non-RL pricing rules.

## Run it (no training, CPU only, about 1-2 minutes)

```bash
docker pull reem21/dsai402-2627-freshprice:final
docker run --rm reem21/dsai402-2627-freshprice:final
```

The default command loads the saved models (`models/`) and evaluates them on 600 fixed held-out test batches (seeds 100000+). It prints:

1. the test table for all baselines and the 3 PPO training seeds (mean ± std across seeds),
2. per-category results,
3. the reward ablation (proposal reward vs full-profit reward) and the PPO vs DQN algorithm comparison,
4. stress tests (demand collapse and surge, over-ordered and small batches),
5. failure analysis (the batches where the agent loses to the best rule),
6. an hour-by-hour example batch and the inference cost per decision.

Every random draw uses a fixed seed and library versions are pinned, so the numbers are identical on every machine. The only lines that change are the elapsed time and the measured milliseconds per decision.

Other modes:

```bash
docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo   # dashboard at http://localhost:8501
docker run --rm reem21/dsai402-2627-freshprice:final test                 # unit tests
docker run --rm reem21/dsai402-2627-freshprice:final evaluate --episodes 50  # quicker evaluation
```

## Problem as an MDP (full spec: `docs/02_mdp_specification.md`)

| | |
|---|---|
| Episode | one batch, from shelving (08:00) to sell-out or expiry; bakery 2 days, meat 3 days, produce 4 days; 15 open hours per day |
| State (14) | stock (absolute and share of batch), hours to expiry, hour of day, weekday, foot-traffic index, units sold last hour, current discount, break-even discount, category |
| Action | discount for the next hour ∈ {0, 10, ..., 70}% |
| Transition | Poisson shoppers (hourly and weekday profile × hidden daily demand level); purchase probability rises with discount and falls with age |
| Reward | `(price·(1−d) − cost)·sold` each hour, `−(cost + disposal)·expired` at expiry; sums exactly to batch profit |

Reward example from the proposal (meat, 130 EGP price, 100 EGP cost, 20% off, 6 sold, 4 expired, 20 EGP disposal): proposal reward 24 − 4·20 = −56; full-profit reward 24 − 4·120 = −456. Both rewards were trained and compared as an ablation.

## Repository layout

```
freshprice/            package: env.py (Gymnasium env), config.py, baselines.py, agents.py, evaluation.py
scripts/train.py       PPO or DQN training (--algo), validation-based checkpointing
scripts/finalize_models.py  writes models/manifest.json and tunes the static-discount baseline
scripts/evaluate.py    default container command
scripts/make_figures.py training curves and figures in results/figures/
app/streamlit_app.py   store-manager dashboard (prototype)
models/                trained PPO weights (3 seeds × 2 reward variants), DQN weights (3 seeds), manifest, tuned baseline
results/               eval_results.json, training logs, figures
docs/                  proposal, MDP spec, final report, feasibility memo, slides, mentor documents
tests/                 environment, reward and agent tests (pytest)
```

## Reproduce training (not needed for the demo)

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
for s in 0 1 2; do
  python scripts/train.py --seed $s --timesteps 500000
  python scripts/train.py --seed $s --timesteps 500000 --reward-mode proposal
  python scripts/train.py --seed $s --timesteps 500000 --algo dqn
done
python scripts/finalize_models.py
python scripts/evaluate.py
python scripts/make_figures.py
```

Training takes about 3-5 minutes per run on one CPU core.

## Build and push the image

```bash
docker build -t reem21/dsai402-2627-freshprice:final .
docker login
docker push reem21/dsai402-2627-freshprice:final
```

Keep the Docker Hub repository private and add the three instructor accounts under **Settings → Collaborators** (read access).

## Limitations

The demand model is a calibrated simulator, not fitted to real point-of-sale data. Its parameters were reviewed with the mentor. A pilot would refit them from a store's hourly sales and markdown history (see `docs/04_feasibility_memo.md`).
