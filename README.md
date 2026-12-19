# FreshPrice: RL Dynamic Discounting to Reduce Food Waste

DSAI 402 Reinforcement Learning · **Track: Innovator / Entrepreneur** · Team *freshprice*  
**Team members:** Abdalrahman Khaled (202201655) · Tasneem Ashraf (202201573) · Reem Ehab (202201373)  
**Mentor:** Omar Khaled Rady (Faculty of Commerce and Business Administration, Helwan University)

Supermarkets must decide every open hour how much to discount perishable batches before expiry. FreshPrice formulates single-batch dynamic markdown pricing in a Gymnasium simulator (`freshprice/env.py`), trains PPO and DQN agents with a reward equal to true batch profit (charging purchase cost plus disposal for expired units), compares them against four non-RL pricing rules, and provides an interactive Streamlit store-manager dashboard (`app/streamlit_app.py`).

---

## System Architecture & Trained Categories

- **Environment (`freshprice/env.py`):** Simulates one perishable batch from shelving at `08:00` until sell-out or expiry (`15` open hours/day, `08:00–23:00`).
- **Trained product categories (`freshprice/config.py`):**
  - `bakery`: 30 EGP price, 20 EGP cost, 3 EGP disposal, 2 days shelf life (30 hours), 33% break-even discount
  - `meat`: 130 EGP price, 100 EGP cost, 20 EGP disposal, 3 days shelf life (45 hours), 23% break-even discount
  - `produce`: 40 EGP price, 28 EGP cost, 5 EGP disposal, 4 days shelf life (60 hours), 30% break-even discount
- **MDP & Partial Observability (`docs/02_mdp_specification.md`):**
  - Including the hidden daily demand multiplier $M \sim \text{LogNormal}(0, 0.25)$, the complete simulator state evolves as a Markov decision process (MDP).
  - Because $M$ is unobserved by the agent—which receives only a **14-dimensional observation vector** (inventory units/100, inventory share, hours left/60, shelf-life share, sin/cos hour of day, weekday factor − 1, smoothed foot-traffic index, units sold last hour, current discount, break-even discount, 3-dim category one-hot) and infers demand indirectly from traffic and sales—the problem from the agent's perspective is **partially observable (a POMDP)**.
  - **Action space:** `Discrete(8)` selecting hourly discount $\delta_t \in \{0, 10, 20, 30, 40, 50, 60, 70\}\%$.
  - **Reward:** $(P(1-\delta_t)-c)\cdot S_t$ per hour and $-(c+w)\cdot \text{expired}$ at expiry (sums exactly to batch profit). Proposal-reward ablation (`-w * expired` only) is also included.

---

## RL Algorithms & Non-RL Baselines

- **PPO (Deployed — `models/ppo_profit_seed0.zip`):** On-policy actor-critic (`stable-baselines3==2.3.2`, `net_arch=[128, 128]`, 38,025 total parameters, `lr=3e-4`, `n_steps=1024`, `batch_size=256`, `n_epochs=10`, `gamma=0.995`, `gae_lambda=0.95`, `ent_coef=0.01`, `clip_range=0.2`, 500k steps, 3 seeds). Selected strictly by highest validation profit on seeds `20000+` (`models/manifest.json`).
- **DQN (Comparison — `models/dqn_profit_seed*.zip`):** Off-policy Q-learning (`net_arch=[128, 128]` Q-network + target network, `lr=1e-4`, replay buffer `200,000`, `learning_starts=10,000`, `batch_size=256`, `gamma=0.995`, `train_freq=4`, `target_update_interval=5,000`, $\epsilon$ `1.0 -> 0.02`, 500k steps, 3 seeds). Included to verify cross-algorithm behavior; PPO stays deployed because it earns +17.4 EGP/batch more and flips prices roughly half as often (6.2 vs. 11.4 changes/batch across seeds).
- **Four non-RL baselines (`freshprice/baselines.py`):**
  1. **No discount:** always `0%`.
  2. **Sticker schedule (today's practice):** `30%` off on the last selling day (final 15 hours), `50%` off in the final 5 hours.
  3. **Sell-through pacing rule:** adjusts discount ±10 pp when remaining inventory share diverges from remaining shelf-life share by >10 pp.
  4. **Best static discount (tuned):** constant `20%` per category (`models/static_discounts.json`), tuned on validation seeds `50000+`.

---

## Docker Hub Submission & Commands

- **Docker Hub Repository (Private):** `reem21/dsai402-2627-freshprice`
- **Image Reference:** `reem21/dsai402-2627-freshprice:final`
- **Collaborators:** Keep repository **private** and add the three instructor Docker Hub usernames (once announced) with **Read** access under **Docker Hub → Repository → Settings → Collaborators**.

```bash
# Pull and run default CPU-only evaluation (no training, no GPU, no downloads)
docker pull reem21/dsai402-2627-freshprice:final
docker run --rm reem21/dsai402-2627-freshprice:final

# Launch interactive store-manager dashboard (open http://localhost:8501 in host browser)
docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo

# Run pytest unit tests inside the container
docker run --rm reem21/dsai402-2627-freshprice:final test

# Optional quicker evaluation
docker run --rm reem21/dsai402-2627-freshprice:final evaluate --episodes 50
```

> Access the dashboard from your host browser at **`http://localhost:8501`** (not `0.0.0.0:8501`).

### Build & Push (Maintainers)

```bash
docker build -t reem21/dsai402-2627-freshprice:final .
docker login
docker push reem21/dsai402-2627-freshprice:final
```

---

## Expected Evaluation Results & Metric Definitions

All test metrics are computed over **600 held-out test batches** (200 per category, seeds `100000..100199`, `30,504` received units) using **matched initial conditions and random seeds**.

Two waste metrics are reported:
- **Mean per-batch waste (`waste_rate`):** arithmetic mean of `expired / initial_inventory` across batches.
- **Unit-weighted waste (`unit_weighted_waste_rate`):** `total_expired / total_units` across the entire test set.

| Policy | Profit/batch (EGP) | Mean batch waste | Unit-weighted waste (Expired / 30,504) | Avg price changes |
|---|---:|---:|---:|---:|
| No discount | −878.3 | 37.51% | 44.25% (13,499) | 0.0 |
| Sticker schedule (30%/50%) | −291.3 | 13.76% | 17.86% (5,447) | 1.6 |
| Best static discount (20%) | −55.1 | 6.00% | 8.26% (2,519) | 0.0 |
| Sell-through pacing rule | −34.9 | 3.67% | 4.03% (1,228) | 5.4 |
| **PPO seed 0 (deployed)** | **222.4** | **1.15%** | **1.53% (466)** | 6.4 |
| **PPO 3-seed mean ± std** | **218.1 ± 5.0** | **1.00% ± 0.27%** | **1.33% ± 0.32%** | 6.2 |
| **DQN 3-seed mean ± std** | **200.7 ± 1.8** | **0.80% ± 0.13%** | **1.09% ± 0.17%** | 11.4 |
| Proposal reward PPO (3-seed mean) | −244.5 ± 94.6 | 16.72% | — | — |

- **Deployed PPO vs. pacing rule:** **+257.3 EGP/batch** (95% CI ± 29.4), wins in **79.0%** of batches, loses in **11.5%**, and reduces expired units by **762** (62.1% fewer expired units; −2.50 pp unit-weighted waste).
- **Measured runtime & hardware context:** **113–116 seconds** inside the `linux/amd64` Docker container (`0.266–0.294 ms` per pricing decision) and **68–124 seconds** locally on Windows CPU with `torch.set_num_threads(1)` (`38,025` PPO parameters).

---

## Local Setup & Reproducibility

- **Supported Python:** **Python 3.10** (`python:3.10.14-slim-bookworm` in Docker; tested locally on Python 3.10.22).
- **Pinned dependencies:** `requirements.txt` (core direct dependencies) and `requirements.lock` (exact 60+ pinned packages used in Docker).

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock
python -m pytest tests/ -v
python scripts/evaluate.py
streamlit run app/streamlit_app.py
```

*(Training is never executed at Docker runtime; `models/` already contains all 9 trained checkpoints (`ppo_profit_seed0..2.zip`, `ppo_proposal_seed0..2.zip`, `dqn_profit_seed0..2.zip`), `models/manifest.json`, and `models/static_discounts.json`. To retrain from scratch, run `scripts/train.py` across seeds `0, 1, 2` for PPO, PPO proposal, and DQN, then `scripts/finalize_models.py`, `scripts/evaluate.py`, and `scripts/make_figures.py`.)*

---

## Repository Structure

```text
freshprice/            env.py (Gymnasium env), config.py, baselines.py, agents.py, evaluation.py, validation.py
scripts/               train.py, finalize_models.py, evaluate.py (Docker default), make_figures.py
app/streamlit_app.py   Interactive store-manager dashboard (Pricing Simulation & AI Pricing Assistant)
.streamlit/config.toml Green Streamlit UI theme
models/                Trained PPO & DQN weights, manifest.json, static_discounts.json
results/               eval_results.json, training logs (results/train_logs/), figures (results/figures/)
docs/                  Proposal, MDP spec, final report, feasibility memo, slides, mentor docs, audit reports
tests/                 Unit tests for environment, reward, agents, and input validation (pytest)
```

- **Key documents:**
  - Final Report: [docs/03_final_report.md](docs/03_final_report.md) ([corrections note](docs/report_corrections.md))
  - Feasibility Memo: [docs/04_feasibility_memo.md](docs/04_feasibility_memo.md)
  - Pitch Presentation: [docs/pdf/Slides.pdf](docs/pdf/Slides.pdf)
  - Final Audit & Checklist: [docs/FINAL_AUDIT_REPORT.md](docs/FINAL_AUDIT_REPORT.md) & [docs/FINAL_SUBMISSION_CHECKLIST.md](docs/FINAL_SUBMISSION_CHECKLIST.md)

---

## Known Limitations

1. **Calibrated simulator, not real POS data:** Demand curves and traffic profiles were calibrated and reviewed with the business mentor (`Omar Khaled Rady`), not fitted to historical supermarket POS transactions; an 8-week store pilot is required to confirm real-world margin impact.
2. **Sustained low demand (`0.5×` shoppers from `t=0`):** Deployed PPO loses less money than pacing (−513.6 vs. −740.5 EGP) but leaves **9.1%** mean batch waste vs. **5.4%** for pacing.
3. **Price change frequency:** Deployed PPO averages **6.4** changes per batch (vs. `1.6` for fixed stickers), requiring electronic shelf labels (ESLs) or constraining updates to 2–3 daily relabel windows in manual stores.
4. **Matched-seed RNG coupling:** `env.reset(seed=...)` matches initial batch conditions across policies, while policy-dependent `Binomial(arrivals, p_buy)` draws in `env.step()` share the episode RNG stream after `t = 0`.

---

## Reinforcement Learning Interaction Cycle

FreshPrice uses a partially observable reinforcement learning
environment for hourly perishable-product pricing.

| Component | Implementation |
|---|---|
| Agent | PPO or DQN |
| Environment | PerishablePricingEnv |
| State | 14-dimensional normalized observation |
| Action | One of eight discounts from 0% to 70% |
| Reward | Sales margin minus expiration losses |
| Next State | Updated inventory, time, traffic and sales |
| Episode | One perishable product batch |
| Termination | Inventory sold out or shelf life reached |
| Truncation | False in the current environment |

### Agent-Environment Interaction

```mermaid
flowchart TD
    A[Reset Environment] --> B[Current State: 14 Features]
    B --> C[Agent: PPO or DQN]
    C --> D[Select Discount Action]
    D --> E[Simulate Customer Arrivals]
    E --> F[Calculate Demand and Sales]
    F --> G[Update Inventory and Time]
    G --> H[Calculate Reward]
    H --> I[Return Next State]
    I --> J{Episode Terminated?}
    J -->|No| B
    J -->|Yes| K[End Episode]
```

### State Transition

At each open-hour decision step, the environment:

1. Converts the selected action into a discount.
2. Calculates the discounted selling price.
3. Samples customer arrivals using a Poisson distribution.
4. Samples purchasing demand using a Binomial distribution.
5. Updates inventory, revenue, recent sales and traffic index.
6. Advances the simulation by one open hour.
7. Checks sell-out and expiration conditions.
8. Calculates the reward and returns the next observation.

The Gymnasium step interface returns:

```python
next_state, reward, terminated, truncated, info = env.step(action)
```

### Worked Transition Example

Consider an illustrative meat batch:

- Current inventory: 50 units.
- Remaining shelf life: 10 open hours.
- Regular price: 130 EGP.
- Purchase cost: 100 EGP.
- Selected action: 2 (20% discount).
- Discounted price: 104 EGP.
- Assume six units are sold during this hour.

The next inventory is 50 - 6 = 44 units.

The remaining shelf life becomes 9 open hours.

The unscaled immediate reward is:

$$
r_t = (104 - 100) \times 6 = 24
$$

The episode continues because inventory remains and the product
has not expired. Other observation features are updated according
to the actual simulated arrivals and traffic index.

This is an illustrative transition, not an experimental result.

### Episode Lifecycle

Each episode starts with a newly initialized product batch,
a randomly selected starting weekday and a hidden demand
multiplier. The initial discount is zero.

Maximum episode lengths:

- Bakery: 30 open-hour decisions.
- Meat: 45 open-hour decisions.
- Produce: 60 open-hour decisions.

An episode terminates earlier if the entire inventory is sold.
At expiry, remaining inventory is counted as expired and the
corresponding expiration penalty is applied.

The agent aims to maximize expected cumulative discounted reward
using gamma = 0.995. The sum of unscaled profit-mode rewards
equals batch profit.

### Implementation References

- State representation: `freshprice/env.py`, `_obs()`.
- Environment initialization: `freshprice/env.py`, `reset()`.
- State transitions: `freshprice/env.py`, `step()`.
- Reward calculation: `freshprice/env.py`, `step_reward()`.
- Product parameters: `freshprice/config.py`.
- Formal specification: [MDP Specification](docs/02_mdp_specification.md).
