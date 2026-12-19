# FreshPrice: Reinforcement Learning for Dynamic Discounting of Perishable Groceries

**Final Report, DSAI 402 Reinforcement Learning, 2026/27**
**Track: Engineer / Entrepreneur** · Team* FreshPrice*: Reem Ehab (202201373), Tasneem Ashraf (202201573), Abdalrahman Khaled (202201655)
**Mentor:** Omar Khaled Rady, Faculty of Commerce and Business Administration, Helwan University
**Docker image:** `reem21/dsai402-2627-freshprice:final`

## Abstract

Supermarkets throw away perishable food that could have been sold at a discount, and they give away margin when they discount too early. We model hourly markdown pricing of one perishable batch as a Markov decision process (MDP) at the simulator level, which is partially observable (a POMDP) from the agent's perspective because daily demand intensity is unobserved. The Gymnasium environment (`PerishablePricingEnv`) includes three product categories (bakery, meat, produce), random batch sizes (20–80 units), hour-of-day and weekday traffic, and a hidden daily demand multiplier. We train PPO agents (3 seeds) with a full-profit reward equal to batch profit, where an expired unit costs its purchase price plus disposal. Evaluated across 600 held-out test batches using matched initial conditions and random seeds, PPO achieves **218.1 ± 5.0 EGP per batch** (3-seed mean ± std) with **1.00% ± 0.27%** mean per-batch waste (**1.33%** mean unit-weighted waste). The fixed sticker schedule stores use today earns **−291.3 EGP** with **13.76%** mean per-batch waste (**17.86%** unit-weighted waste), and the best non-RL rule (an inventory-aware sell-through pacing rule) earns **−34.9 EGP** with **3.67%** mean per-batch waste (**4.03%** unit-weighted waste). The deployed PPO agent (`ppo_profit_seed0.zip`, **222.4 EGP/batch**, **1.15%** mean per-batch waste, **1.53%** unit-weighted waste; 466 of 30,504 units expired) beats the pacing rule by **+257.3 EGP per batch** (paired 95% CI ±29.4) and wins in 79.0% of batches. In a 3-seed comparison under the same environment, full-profit reward, `128×128` hidden MLP width, and 500k-step budget, DQN achieves **200.7 ± 1.8 EGP** and **0.80%** mean per-batch waste (**1.09%** unit-weighted waste), but changes prices nearly twice as often (11.4 vs. 6.2 changes/batch across PPO seeds; 6.4 for deployed PPO), so PPO remains the deployed model. A reward ablation shows that the simplified Week 4 proposal reward—which charges only the disposal fee for waste—yields **−244.5 EGP/batch** and **16.72%** mean per-batch waste. Under sustained low demand (`0.5×` shoppers from episode start), PPO achieves higher profit than the pacing rule (−513.6 vs. −740.5 EGP) but incurs higher waste (9.1% vs. 5.4%). The default Docker evaluation runs CPU-only without training (113–116 s inside the `linux/amd64` Docker container; 82–124 s measured locally on Windows CPU).

## 1. Problem and domain

A fresh department receives batches of meat, bread and vegetables that must be sold within 2 to 4 days. Each open hour the store chooses a price. Keeping full price protects margin but risks expiry. An expired item loses its purchase cost, costs money to dispose of, and is wasted food. Discounting sells the stock, but discounting too early gives away margin on units that would have sold at full price.

Today Egyptian supermarkets (Carrefour, Spinneys, Seoudi, Metro, Kazyon, Hyper One and others) mostly mark down by hand: staff add 25–30% stickers on the last day and deeper ones in the final hours. The rule ignores how much stock is left and how busy the store is.

**Why RL.** Each discount changes the remaining stock and therefore every later decision. The cost of under-discounting only appears at expiry, and the day's demand level is unknown and must be inferred from live sales. A one-time forecast cannot choose a price path, and a fixed rule cannot adapt to stock and traffic. This is a sequential decision problem under uncertainty, which is what RL is designed for.

**Who it matters to.** Fresh-department and store managers are judged on sales and shrink. Fresh categories have thin margins: for meat at 130 EGP with 100 EGP cost, one expired pack (−120 EGP including disposal) wipes out the margin of four packs sold at full price. Food waste is also a public issue: UNEP estimates 1.05 billion tonnes of food were wasted in 2022, about 131 million tonnes of it in retail [1].

## 2. Mentor involvement

Our mentor, Omar Khaled Rady (Faculty of Commerce and Business Administration, Helwan University), validated the problem statement and the cost structure. At the Week-10 review, he examined the reward example from our Week-4 proposal (`docs/01_proposal.md` / `Proposal_Week4.pdf`, Section 6), which charged an expired pack only the 20 EGP disposal fee (reward −56 for 6 packs sold at 20% off and 4 expired). Because the store has already paid 100 EGP for each expired pack, its true economic loss is 120 EGP per expired unit (reward −456 for the same example). Following his review, we adopted the full-profit reward and kept the Week-4 proposal reward as an ablation (Section 6.3). His verification template is in Appendix A (`docs/06_mentor_feedback_and_verification.md`, Section C).

## 3. MDP formulation and partial observability

| Element | Definition |
|---|---|
| Episode | One batch of one product from shelving (08:00, random weekday) to sell-out or expiry. 15 open hours per day; bakery 2 days (30 steps), meat 3 days (45), produce 4 days (60). Batch size uniform 20–80 units. |
| Observation (14 values in `[−1, 1]`) | Stock (`/100` and share of batch), hours to expiry (`/60` and share of shelf life), sin/cos of hour, weekday traffic factor `− 1`, smoothed foot-traffic index (`actual/expected` shoppers, capped at 3 and divided by 3), units sold last hour (`/20`), current discount, break-even discount `1 − c/P`, product one-hot (3 dims). |
| Action | `Discrete(8)`: discount for the next hour ∈ `{0, 10, 20, 30, 40, 50, 60, 70}%` |
| Transition | Shoppers $A_t \sim \text{Poisson}(\text{base} \times \text{hourly\_profile} \times \text{weekday\_factor} \times M)$, with hidden daily demand multiplier $M \sim \text{LogNormal}(0, 0.25)$. Purchase probability $p_t = \sigma(u_0 + \beta \cdot \delta_t - \gamma \cdot \text{age}_t)$. Sales $S_t = \min(\text{stock}_t, \text{Binomial}(A_t, p_t))$. |
| Reward | $r_t = (P(1 - \delta_t) - c) \cdot S_t$ each hour; at expiry $-(c + w) \cdot \text{expired}$. Rewards sum exactly to batch profit (verified by unit test). |
| Discount factor | $\gamma = 0.995$ |

| Category | Price (EGP) | Cost (EGP) | Disposal (EGP) | Shelf life | Break-even discount |
|---|---:|---:|---:|---|---|
| Bakery | 30 | 20 | 3 | 2 days (30 h) | 33% |
| Meat | 130 | 100 | 20 | 3 days (45 h) | 23% |
| Produce | 40 | 28 | 5 | 4 days (60 h) | 30% |

**MDP vs. POMDP distinction.** Including the hidden daily demand multiplier $M$, the complete simulator state evolves as a Markov decision process (MDP). However, the agent does not directly observe $M$; it receives only the 14-dimensional partial observation vector $o_t$ and must infer demand conditions indirectly from the smoothed foot-traffic index and recent hourly sales. From the agent's perspective, the control problem is therefore partially observable (a POMDP). The demand parameters are calibrated so that without discounts roughly 37.5% of a batch expires on average (44.25% of total units). Full details are in `docs/02_mdp_specification.md`.

## 4. Non-RL baselines

1. **No discount:** always charges 0% discount until expiry.
2. **Sticker schedule (today's practice):** 30% off during the last selling day (final 15 open hours), 50% off in the final 5 open hours.
3. **Sell-through pacing rule:** raises the discount by 10 percentage points when the share of stock left exceeds the share of shelf life left by more than 10 percentage points, and lowers it by 10 points when stock is ahead of schedule by more than 10 points.
4. **Best static discount (tuned):** one constant discount per category, grid-searched on 200 validation batches per category (seeds 50000+). The tuned optimum was 20% for all three categories (`models/static_discounts.json`).

## 5. Agent and training

**PPO configuration.** We train PPO (`stable-baselines3==2.3.2`) with an actor-critic MLP policy (`net_arch=[128, 128]`, 38,025 total parameters across policy and value networks), 4 parallel `DummyVecEnv` environments, 500,000 timesteps per seed, learning rate `3e-4`, `n_steps=1024`, `batch_size=256`, `n_epochs=10`, `gamma=0.995`, `gae_lambda=0.95`, `ent_coef=0.01`, and `clip_range=0.2`. Training rewards are divided by `10 × price` (`REWARD_SCALE = 10.0`) so categories with different price levels share comparable gradient scales. Every 20,000 steps, the greedy deterministic policy is evaluated on 120 fixed validation batches (40 per category, seeds `20000..20039`), saving the highest-profit checkpoint. We trained seeds 0, 1, and 2 under the full-profit reward (`models/ppo_profit_seed*.zip`) and the same three seeds under the Week-4 proposal reward (`models/ppo_proposal_seed*.zip`). We deploy `ppo_profit_seed0.zip` based solely on the highest validation profit (284.35 EGP, `models/manifest.json`), never test performance, and report all three seeds.

**DQN comparison configuration.** To test whether our findings depend on policy-gradient training, we also trained DQN (`stable-baselines3==2.3.2`) over the same environment, full-profit reward, `128×128` hidden MLP width, 4 parallel environments, 500,000 timesteps, `batch_size=256`, `gamma=0.995`, and the same 3 seeds and validation checkpointing (`models/dqn_profit_seed*.zip`). Because DQN is off-policy value-based learning rather than on-policy actor-critic, its algorithm-specific architecture (Q-network plus target network) and hyperparameters differ: learning rate `1e-4`, replay buffer `200,000`, `learning_starts=10,000`, `train_freq=4`, `gradient_steps=1`, `target_update_interval=5,000`, and linear $\epsilon$-greedy decay from `1.0` to `0.02` over the first 20% of steps.

![Training curves](../results/figures/training_curves.png)

*Figure 1. Validation profit and waste during training for PPO (both rewards) and DQN (mean over 3 seeds; shaded band = min–max across seeds). Dashed and dotted lines show the sticker and pacing rules on the same validation batches.*

Full-profit PPO passes the pacing rule after roughly 40k steps and reaches ~278–284 EGP/batch on validation with tight seed consistency. Proposal-reward PPO stays negative (−44 to −143 EGP best validation) and plateaus at 15–20% waste. DQN lags during its 10k random warm-up and plateaus around 250–260 EGP/batch on validation, below PPO.

## 6. Results

### Evaluation protocol, fairness, and waste metric definitions

All test metrics come from **600 held-out test batches** (200 per category, seeds `100000..100199`, never used during training or validation, totaling **30,504** received units). **Policies are evaluated using matched initial conditions and random seeds** (`env.reset(seed=seed+i)` sets the same initial inventory, starting weekday, and hidden demand multiplier $M$ for every policy). Because `env.step()` draws `Binomial(arrivals, p_buy)` from the same per-episode RNG stream where $p_{\text{buy}}$ depends on the policy's discount, subsequent hourly arrivals and purchase draws can diverge after step $t = 0$; strict common-random-number stream separation is noted as future work.

We report two distinct waste definitions:
1. **Mean per-batch waste rate (`waste_rate`):** the arithmetic mean of $\text{expired} / \text{initial\_inventory}$ across all 600 test batches (weights each batch equally).
2. **Unit-weighted waste rate (`total_expired / total_units`):** total expired units divided by total received units across the test set (weights larger batches proportionally; e.g., for deployed PPO seed 0, $466 / 30{,}504 = 1.53\%$).

Throughout this report, differences between rates in percentage points (pp) are explicitly distinguished from relative percentage reductions (e.g., 466 vs. 1,228 expired units is a **−2.50 pp** unit-weighted reduction and **62.1% fewer expired units**).

### 6.1 Overall test results

| Policy | Profit/batch (EGP) | Mean batch waste | Unit-weighted waste (Expired / 30,504) | Revenue recovered | Avg discount | Price changes |
|---|---:|---:|---:|---:|---:|---:|
| No discount | −878.3 | 37.51% | 44.25% (13,499) | 62.5% | 0.0% | 0.0 |
| Sticker schedule (30%/50%) | −291.3 | 13.76% | 17.86% (5,447) | 73.8% | 15.1% | 1.6 |
| Best static discount (20%) | −55.1 | 6.00% | 8.26% (2,519) | 75.2% | 20.0% | 0.0 |
| Sell-through pacing rule | −34.9 | 3.67% | 4.03% (1,228) | 77.6% | 19.5% | 5.4 |
| **RL PPO seed 0 (deployed)** | **222.4** | **1.15%** | **1.53% (466)** | **83.7%** | 15.4% | 6.4 |
| RL PPO seed 1 | 212.7 | 1.15% | 1.49% (456) | 83.4% | 15.7% | 5.5 |
| RL PPO seed 2 | 219.3 | 0.69% | 0.95% (291) | 83.6% | 16.0% | 6.9 |
| **PPO 3-seed mean ± std** | **218.1 ± 5.0** | **1.00% ± 0.27%** | **1.33% ± 0.32%** | 83.6% | 15.7% | 6.2 |

Profit is negative for all four non-RL baselines because initial batch purchase cost is paid up front and meat margins are thin. Against the best non-RL baseline (sell-through pacing rule), the deployed PPO agent (`ppo_profit_seed0.zip`) earns **+257.3 EGP per batch** (paired 95% CI ± 29.4 EGP), outperforming pacing in **79.0%** of batches and losing in **11.5%**. It reduces expired units from 1,228 to 466 (**762 fewer expired units**, a **62.1% relative reduction** in expired units and **−2.50 pp** in unit-weighted waste). Against today's sticker schedule, deployed PPO earns **+513.7 EGP per batch** and reduces expired units from 5,447 to 466 (**4,981 fewer expired units**, **91.4% fewer units** and **−16.33 pp** unit-weighted waste).

![Test results](../results/figures/test_results.png)

*Figure 2. Test profit (error bar = std over 3 PPO seeds) and mean per-batch food waste across 600 test batches.*

### 6.2 Per-category breakdown (deployed PPO seed 0)

| Category | Sticker profit / batch waste | Pacing profit / batch waste | Deployed PPO profit / batch waste (unit-weighted) |
|---|---:|---:|---:|
| Bakery | 74.9 / 7.5% | 105.6 / 3.8% | **209.1 / 1.3%** (1.70%, 173 / 10,168) |
| Meat | −783.5 / 13.2% | −254.3 / 3.7% | **252.7 / 1.0%** (1.29%, 131 / 10,168) |
| Produce | −165.3 / 20.6% | 44.1 / 3.5% | **205.3 / 1.2%** (1.59%, 162 / 10,168) |

### 6.3 Reward ablation (3 seeds each)

| Reward | Profit/batch (3-seed mean ± std) | Mean batch waste |
|---|---:|---:|
| Proposal reward: `−w × expired` (disposal only) | −244.5 ± 94.6 | 16.72% |
| Full-profit reward: `−(c + w) × expired` | **218.1 ± 5.0** | **1.00%** |

Under the Week-4 proposal reward, an expired meat pack penalizes the agent only 20 EGP, whereas selling it at 50% off (65 EGP − 100 EGP cost) yields a −35 EGP step reward. The agent therefore prefers letting units expire rather than discounting deeply. Accounting for sunk purchase cost (`c + w`) aligns the RL objective with store profit and drives mean per-batch waste from 16.72% down to 1.00%.

### 6.4 Algorithm comparison: PPO vs. DQN (3 seeds each)

| Agent (full-profit reward, 500k steps) | Profit/batch (EGP) | Mean batch waste | Unit-weighted waste (Expired / 30,504) | Revenue recovered | Avg discount | Price changes |
|---|---:|---:|---:|---:|---:|---:|
| PPO seed 0 (deployed) | 222.4 | 1.15% | 1.53% (466) | 83.7% | 15.4% | 6.4 |
| PPO seed 1 | 212.7 | 1.15% | 1.49% (456) | 83.4% | 15.7% | 5.5 |
| PPO seed 2 | 219.3 | 0.69% | 0.95% (291) | 83.6% | 16.0% | 6.9 |
| **PPO 3-seed mean ± std** | **218.1 ± 5.0** | **1.00% ± 0.27%** | **1.33% ± 0.32%** | **83.6%** | **15.7%** | **6.2** |
| DQN seed 0 | 202.7 | 0.88% | 1.21% (368) | 82.9% | 16.5% | 12.3 |
| DQN seed 1 | 199.2 | 0.86% | 1.16% (354) | 83.1% | 16.3% | 11.0 |
| DQN seed 2 | 200.3 | 0.65% | 0.89% (273) | 82.9% | 16.7% | 11.0 |
| **DQN 3-seed mean ± std** | **200.7 ± 1.8** | **0.80% ± 0.13%** | **1.09% ± 0.17%** | **83.0%** | **16.5%** | **11.4** |

Both RL algorithms beat all four non-RL baselines by over 235 EGP/batch, showing that the profit and waste gains hold across fundamentally different RL families. Comparing the two:

- **Advantages of PPO:** Earns **+17.4 EGP/batch** more on average than DQN (and every individual PPO seed outperforms every DQN seed), recovers slightly more full-price revenue (83.6% vs. 83.0%), and changes prices roughly half as often (**6.2 vs. 11.4 changes/batch** across seeds; **6.4** for deployed PPO seed 0).
- **Advantages of DQN:** Achieves slightly lower waste (**0.80%** vs. **1.00%** mean per-batch waste; **1.09%** vs. **1.33%** unit-weighted waste) and tighter cross-seed profit variance (±1.8 vs. ±5.0 EGP) by discounting slightly deeper (16.5% vs. 15.7%).
- **Why PPO remains deployed:** Operational feasibility. Greedy `argmax` selection over nearly tied Q-values causes DQN to oscillate between adjacent discount levels (11.4 changes per batch vs. 6.4 for deployed PPO). Frequent hourly price flipping creates excessive relabeling labor in manual-sticker stores and risks shopper confusion even with electronic shelf labels (ESLs). Because simulator samples are inexpensive, DQN's replay-buffer sample efficiency does not outweigh PPO's higher profit and smoother pricing trajectory.

### 6.5 What the agent learned

![Policy map](../results/figures/policy_map.png)

*Figure 3. Greedy discount chosen by the deployed PPO agent as a function of open hours since shelving and share of stock left (80-unit batch, Wednesday, normal traffic).*

The learned policy forms a smooth markdown surface: it maintains full price while stock is on track to sell out, discounts earlier and deeper when inventory is high relative to remaining shelf life, and cuts below the break-even discount only late in shelf life when expiry is otherwise likely. It also raises prices back toward 0% during predictable peak windows (evenings and Thursday/Friday).

![Example](../results/figures/example_episode.png)

*Figure 4. Meat, 60 packs, shelved Thursday 08:00. Sticker schedule waits too long and sells out at 30–50% off (−163 EGP). Pacing earns 383 EGP. Deployed PPO discounts 10–20% early, holds 0% during busy Friday peak, and earns 500 EGP.*

### 6.6 Robustness (stress tests, 300 batches each)

| Scenario | Sticker profit / waste | Pacing profit / waste | Deployed PPO profit / waste |
|---|---:|---:|---:|
| Sustained low demand (`0.5×` shoppers from `t=0`) | −1361.4 / 42.0% | −740.5 / **5.4%** | **−513.6** / 9.1% |
| Demand surge (`1.6×` shoppers) | 469.3 / 0.9% | 468.2 / 2.3% | **593.5 / 0.3%** |
| Over-ordered batch (100 units; training max 80) | −2715.6 / 48.2% | −1376.1 / 5.7% | **−851.8 / 5.6%** |
| Small batch (10 units; training min 20) | 171.9 / 0.0% | 171.9 / 0.0% | **172.7 / 0.0%** |

*(Values report mean profit per batch in EGP / mean per-batch waste.)*

The agent generalizes well to batch sizes outside its `[20, 80]` training range and to demand surges. Under **sustained low demand** (`demand_multiplier = 0.5` fixed from episode start—not a mid-episode drop), PPO still loses less money than both baselines (−513.6 vs. −740.5 EGP for pacing), **but wastes more food than the pacing rule (9.1% vs. 5.4% mean batch waste; 1,697 vs. 801 expired units)**. Because `M = 0.5` lies far in the left tail of the `LogNormal(0, 0.25)` training distribution (~0.3% probability), PPO adapts its `traffic_index` belief too conservatively and does not discount deeply enough to clear stock before expiry.

### 6.7 Failure analysis

- Deployed PPO loses to the pacing rule in **69 of 600 test batches (11.5%)**. The worst single-batch losses occur on large meat batches under normal demand where PPO discounted slightly early (−1,123 vs. −775 EGP) and medium meat batches under strong demand where PPO gave away 200–300 EGP of margin that pacing retained.
- On weak-demand test batches (`M < 0.75`), PPO's mean per-batch waste rises from 1.15% overall to **3.2%**.
- PPO averages **6.4 price changes per batch** (vs. 1.6 for stickers). This is practical only with ESLs or a constrained daily relabel schedule (2–3 fixed updates/day).
- The simulator is calibrated rather than fitted to real POS transactions; policy rankings are our empirical claim, and store trials are required to verify real-world EGP magnitude.

## 7. Innovator perspective: from prototype to product

**Market and problem:** Fresh-department and store managers at Egyptian and Gulf supermarket chains currently rely on manual markdown stickers or rigid schedules. In simulation, deployed PPO recovers 83.7% of full-price revenue vs. 73.8% under stickers.

**Illustrative simulation scenario (assumptions explicit):** Assuming a mid-size supermarket runs **40 perishable batches per day** across **365 days per year** (14,600 batches/year), scaling the deployed PPO seed 0 simulator gain over the **sticker schedule** (`+513.7 EGP/batch`) gives **≈ 7.50 M EGP/year** and **≈ 121,204 fewer expired units/year** (`8.30` units/batch saved). Relative to the **sell-through pacing rule** (`+257.3 EGP/batch`), the corresponding illustrative figure is **≈ 3.76 M EGP/year** and **≈ 18,542 fewer expired units/year** (`1.27` units/batch saved). These figures are simulation-based illustrative scenarios—not verified financial forecasts—and real POS data plus a store pilot are required before commercial claims.

**Scaling and prototype:** Production requires hourly POS calibration, read-only ERP/POS integration, ESLs (or capped daily relabel prompts), manager overrides and discount caps, and an 8-week single-store pilot (`docs/04_feasibility_memo.md`). The interactive store-manager prototype launches via `docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo` (opened at `http://localhost:8501`), supporting all six pricing policies, PPO vs. DQN comparison, and an AI Pricing Assistant with input validation and below-cost warnings.

## 8. Reproducibility and engineering

- **Evaluation command:** `docker run --rm reem21/dsai402-2627-freshprice:final` loads the saved models and runs full 600-batch test evaluation, reward ablation, PPO vs. DQN comparison, stress tests, failure analysis, and an example trace on CPU without training or network access. Measured runtime is **113–116 seconds** inside the `linux/amd64` Docker container (`0.266–0.294 ms` per pricing decision) and **68–124 seconds** locally on Windows CPU (**38,025** PPO parameters).
- **Dashboard command:** `docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo` (access at `http://localhost:8501`).
- **Unit test command:** `docker run --rm reem21/dsai402-2627-freshprice:final test` (runs the full `pytest` suite including the 13 core tests).
- **Determinism:** Fixed seeds (`TEST_SEED = 100000`, `VALIDATION_SEED = 20000`, `STRESS_SEED = 300000`), `torch.set_num_threads(1)`, pinned dependencies in `requirements.lock`, and pinned base image `python:3.10.14-slim-bookworm`.

## 9. Conclusion

RL is well suited to perishable markdown pricing when the reward reflects true economic loss (`c + w` per expired unit). Across 600 held-out test batches, 3-seed PPO earns **218.1 ± 5.0 EGP/batch** with **1.00% ± 0.27%** mean per-batch waste (deployed seed 0: **222.4 EGP**, **1.15%** batch waste, **1.53%** unit-weighted waste), beating the best non-RL baseline by **+257.3 EGP/batch** and cutting expired units by 62.1% vs. pacing (91.4% vs. stickers). A 3-seed DQN comparison achieves **200.7 ± 1.8 EGP** and **0.80%** mean per-batch waste, confirming cross-algorithm robustness while keeping PPO as the deployed model due to higher profit and nearly half as many price changes (6.2 vs. 11.4). Key remaining limitations are higher waste under sustained low demand (`0.5×`), frequent price changes for non-ESL stores, and reliance on a calibrated simulator prior to POS pilot calibration.

## References

1. UNEP (2024). *Food Waste Index Report 2024*. United Nations Environment Programme.
2. Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
3. Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529–533.
4. Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR* 22(268).
5. Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
6. Gallego, G. & van Ryzin, G. (1994). Optimal dynamic pricing of inventories with stochastic demand over finite horizons. *Management Science* 40(8).
7. Sutton, R. & Barto, A. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.

## Appendix A: Mentor comment

*(Paste the mentor's signed verification note or email here. Template: `docs/06_mentor_feedback_and_verification.md`, section C.)*

## Appendix B: Team contributions

| Member | Main contributions |
|---|---|
| Reem Ehab | Problem and domain research, baselines, feasibility memo and business case, dashboard prototype  |
| Tasneem Ashraf | MDP formulation, reward design and ablation, robustness and failure analysis, scaling plan |
| Abdalrahman Khaled | Agent training, evaluation, Docker image, live demo |

*(Edit to match who actually did what.)*
