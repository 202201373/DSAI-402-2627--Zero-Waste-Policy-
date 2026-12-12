# FreshPrice: Reinforcement Learning for Dynamic Discounting of Perishable Groceries

**Final Report, DSAI 402 Reinforcement Learning, 2026/27**
**Track: Innovator / Entrepreneur** · Team *freshprice*: Reem Ehab (202201373), Tasneem Ashraf (202201573), Abdalrahman Khaled (202201655)
**Mentor:** Omar Khaled Rady, Faculty of Commerce and Business Administration, Helwan University
**Docker image:** `reem21/dsai402-2627-freshprice:final`

## Abstract

Supermarkets throw away perishable food that could have been sold at a discount, and they give margin away when they discount too early. We model hourly markdown pricing of one perishable batch as a Markov decision process and implement it as a Gymnasium environment. The environment has three product categories (bakery, meat, produce), random batch sizes, hour-of-day and weekday traffic, and a hidden daily demand level. We train PPO agents (3 seeds) with a reward equal to batch profit, where an expired unit costs its purchase price plus disposal. On 600 held-out test batches the agents earn **218 ± 5 EGP per batch** (mean ± std over seeds) and waste **1.0%** of units. The fixed sticker schedule stores use today earns **−291 EGP** with **13.8%** waste, and the best non-RL rule (an inventory-aware pacing rule) earns **−35 EGP** with **3.7%** waste. The deployed agent beats that rule by **+257 EGP per batch** (95% CI ±29) and wins in 79% of batches. An algorithm comparison with DQN (same environment, reward, network and budget) gives **201 ± 2 EGP** and **0.8%** waste, so PPO earns more but DQN is a close second. A reward ablation shows that the simplified reward from our proposal, which charges only the disposal fee for waste, produces agents that let **16.7%** of food expire. The agent's weakest case is a sudden demand collapse: it beats the rules on profit but wastes more than the pacing rule (9.1% vs 5.4%). Everything runs from one Docker command on CPU in about 40 seconds.

## 1. Problem and domain

A fresh department receives batches of meat, bread and vegetables that must be sold within 2 to 4 days. Each open hour the store chooses a price. Keeping full price protects margin but risks expiry. An expired item loses its purchase cost, costs money to dispose of, and is wasted food. Discounting sells the stock, but discounting too early gives away margin on units that would have sold at full price.

Today Egyptian supermarkets (Carrefour, Spinneys, Seoudi, Metro, Kazyon, Hyper One and others) mostly mark down by hand: staff add 25-30% stickers on the last day and deeper ones in the final hours. The rule ignores how much stock is left and how busy the store is.

**Why RL.** Each discount changes the remaining stock and therefore every later decision. The cost of under-discounting only appears at expiry, and the day's demand level is unknown and must be inferred from live sales. A one-time forecast cannot choose a price path, and a fixed rule cannot adapt to stock and traffic. This is a sequential decision problem under uncertainty, which is what RL is designed for.

**Who it matters to.** Fresh-department and store managers are judged on sales and shrink. Fresh categories have thin margins: for meat at 130 EGP with 100 EGP cost, one expired pack (−120 EGP including disposal) wipes out the margin of four packs sold at full price. Food waste is also a public issue: UNEP estimates 1.05 billion tonnes of food were wasted in 2022, about 131 million tonnes of it in retail [1].

## 2. Mentor involvement

Our mentor, Omar Khaled Rady (business, Helwan University), validated the problem statement and the cost structure. At the week-10 review he examined the reward. Our proposal's example charged an expired pack only the 20 EGP disposal fee (reward −56). The store has already paid 100 EGP for that pack, so its real loss is 120 EGP (reward −456 for the same example). We adopted the full-profit reward and kept the proposal reward as an ablation (Section 6.3). His final comment is in Appendix A.

## 3. MDP formulation

| Element | Definition |
|---|---|
| Episode | One batch of one product from shelving (08:00, random weekday) to sell-out or expiry. 15 open hours per day; bakery 2 days (30 steps), meat 3 days (45), produce 4 days (60). Batch size uniform 20-80 units. |
| State (14 values) | Stock (/100 and as a share of the batch), hours to expiry (absolute and as a share of shelf life), sin/cos of hour, weekday traffic factor, smoothed foot-traffic index (actual/expected shoppers), units sold last hour, current discount, break-even discount 1 − c/P, product one-hot |
| Action | Discount for the next hour ∈ {0, 10, 20, 30, 40, 50, 60, 70}% |
| Transition | Shoppers A_t ~ Poisson(base × hourly profile × weekday factor × M), with hidden daily demand M ~ LogNormal(0, 0.25). Purchase probability p_t = σ(u0 + β·discount − γ·age). Sales S_t = min(stock, Binomial(A_t, p_t)). |
| Reward | r_t = (P(1 − δ_t) − c)·S_t each hour; at expiry −(c + w)·expired. The rewards sum exactly to batch profit (unit-tested). |
| Discount factor | γ = 0.995 |

| Category | Price | Cost | Disposal | Shelf life | Break-even discount |
|---|---|---|---|---|---|
| Bakery | 30 | 20 | 3 | 2 days | 33% |
| Meat | 130 | 100 | 20 | 3 days | 23% |
| Produce | 40 | 28 | 5 | 4 days | 30% |

Because M is hidden, the problem is partially observed. The agent sees only its noisy consequences (the foot-traffic index and recent sales). The demand parameters are calibrated so that without discounts about 37% of a batch expires. Full details are in the MDP specification (Week 7 document).

## 4. Non-RL baselines

1. **No discount.**
2. **Sticker schedule** (today's practice): 30% off on the last selling day, 50% in the final 5 hours.
3. **Sell-through pacing rule:** raise the discount 10 points when the share of stock left exceeds the share of shelf life left by more than 10 points; lower it when stock is well ahead of schedule.
4. **Best static discount:** one constant discount per category, grid-searched on 200 validation batches per category. The result was 20% for all three.

## 5. Agent and training

PPO (stable-baselines3 2.3.2) with an MLP of 128×128 units (38k parameters), 4 parallel environments, 500k steps, learning rate 3e-4, n_steps 1024, batch size 256, 10 epochs, entropy coefficient 0.01. Rewards are divided by 10 × price for training. Every 20k steps the greedy policy is evaluated on 120 fixed validation batches (seeds 20000+) and the best checkpoint is kept. We trained seeds 0, 1 and 2 with the full-profit reward and the same three seeds with the proposal reward. Each run takes about 3 minutes on one CPU core. We deploy the seed with the best validation profit (seed 0), but we report all seeds.

For an algorithm comparison we also trained DQN on the same environment and full-profit reward, with the same 128×128 network, 500k steps, 3 seeds and validation checkpointing: learning rate 1e-4, replay buffer 200k, 10k warm-up steps, batch size 256, train every 4 steps, target network update every 5k steps, ε decayed from 1.0 to 0.02 over the first 20% of training.

![Training curves](../results/figures/training_curves.png)

*Figure 1. Validation profit and waste during training for PPO (both rewards) and DQN (mean over 3 seeds; band = min-max). Dashed and dotted lines show the sticker and pacing rules on the same validation batches.*

The full-profit agents pass the pacing rule after about 40k steps and level off around 280 EGP per validation batch, with very little spread between seeds. The proposal-reward agents never reach the pacing rule and settle at 15-20% waste. DQN learns more slowly at first (its first 10k steps are random exploration) and levels off around 250 EGP per validation batch, below PPO.

## 6. Results

All numbers come from 600 held-out test batches (200 per category, seeds 100000-100199), with identical batches for every policy. The default Docker command prints them.

### 6.1 Overall

| Policy | Profit/batch (EGP) | Waste | Revenue recovered | Avg discount | Price changes |
|---|---|---|---|---|---|
| No discount | −878.3 | 37.5% | 62.5% | 0.0% | 0.0 |
| Sticker schedule (today) | −291.3 | 13.8% | 73.8% | 15.1% | 1.6 |
| Sell-through pacing rule | −34.9 | 3.7% | 77.6% | 19.5% | 5.4 |
| Best static discount (20%) | −55.1 | 6.0% | 75.2% | 20.0% | 0.0 |
| **RL PPO seed 0 (deployed)** | **222.4** | **1.2%** | **83.7%** | 15.4% | 6.4 |
| RL PPO seed 1 | 212.7 | 1.1% | 83.4% | 15.7% | 5.5 |
| RL PPO seed 2 | 219.4 | 0.7% | 83.6% | 16.0% | 6.9 |
| **RL mean ± std over seeds** | **218.2 ± 5.0** | **1.0% ± 0.3%** | | | |

Profit is negative for the rules because the batch cost is paid up front and meat margins are thin. Every policy faces the same batches, so only the differences matter. Against the best rule, the deployed agent earns **+257.3 EGP per batch** (paired 95% CI ±29.4), is better in 79.0% of batches and worse in 11.5%. It throws away 466 units instead of 1,228 (out of 30,504 received). Against today's sticker practice, it earns +514 EGP per batch and throws away 91% fewer units.

![Test results](../results/figures/test_results.png)

*Figure 2. Test profit (error bar = std over RL seeds) and waste.*

### 6.2 Per category (deployed agent)

| Category | Sticker profit / waste | Pacing profit / waste | RL profit / waste |
|---|---|---|---|
| Bakery | 74.9 / 7.5% | 105.6 / 3.8% | **209.1 / 1.3%** |
| Meat | −783.5 / 13.2% | −254.3 / 3.7% | **252.7 / 1.0%** |
| Produce | −165.3 / 20.6% | 44.1 / 3.5% | **205.3 / 1.2%** |

### 6.3 Reward ablation

| Reward | Profit/batch (mean of 3 seeds) | Waste |
|---|---|---|
| Proposal: −w × expired (disposal only) | −244.5 | 16.7% |
| Full profit: −(c + w) × expired | **218.2** | **1.0%** |

Under the proposal reward, an expired meat pack costs 20 EGP, while selling it at 50% off costs 35 EGP (65 − 100). The agent therefore prefers to let food expire. Getting the reward right is the single biggest design decision in this project, and it is the point where the mentor's business input mattered most.

### 6.3b Algorithm comparison: PPO vs DQN

| Agent (full-profit reward) | Profit/batch | Waste | Revenue recovered | Avg discount | Price changes |
|---|---|---|---|---|---|
| RL PPO seed 0 / 1 / 2 | 222.4 / 212.7 / 219.4 | 1.2% / 1.1% / 0.7% | 83.4-83.7% | 15.4-16.0% | 5.5-6.9 |
| RL DQN seed 0 / 1 / 2 | 202.7 / 199.2 / 200.3 | 0.9% / 0.9% / 0.6% | 82.9-83.1% | 16.3-16.7% | 11.0-12.3 |
| **PPO mean ± std** | **218.2 ± 5.0** | 1.0% | | | |
| DQN mean ± std | 200.7 ± 1.8 | **0.8%** | | | |

Both algorithms beat every non-RL rule by more than 230 EGP per batch, so the main result does not depend on the choice of algorithm. PPO earns about 17 EGP more per batch, and every PPO seed beats every DQN seed. DQN discounts slightly deeper, wastes slightly less (0.8% vs 1.0%) and varies less between seeds, but it changes the price about twice as often (11-12 vs 6 changes per batch). In a store that relabels shelves by hand this is a real cost. Its greedy argmax over Q-values flips between neighbouring discounts whose values are almost equal. We keep PPO as the deployed agent. Because the simulator provides unlimited data, DQN's sample-efficiency advantage from replay matters little here. We did not tune either algorithm's hyperparameters beyond common defaults, so a tuned DQN could close part of the gap.

### 6.4 What the agent learned

![Policy map](../results/figures/policy_map.png)

*Figure 3. Greedy discount as a function of time since shelving and share of stock left (80-unit batch, normal traffic).*

The policy is a smooth markdown curve. It keeps full price while the batch is on track to sell out, and it discounts earlier and deeper the more stock is left relative to time. It goes past the break-even discount (selling below cost) only when stock is high late in shelf life, which is exactly when the alternative is expiry. It also lowers the discount at evening peaks and on busy days (the example below drops to 0% on Friday).

![Example](../results/figures/example_episode.png)

*Figure 4. Meat, 60 packs, shelved Thursday. The sticker rule waits too long and then sells out at 30-50% off (−163 EGP). The pacing rule earns 383 EGP. The agent discounts 10-20% early, holds full price on busy Friday, and earns 500 EGP.*

### 6.5 Robustness (stress tests, 300 batches each)

| Scenario | Sticker | Pacing rule | RL agent |
|---|---|---|---|
| Demand collapse (×0.5 shoppers) | −1361 / 42.0% | −741 / **5.4%** | **−514** / 9.1% |
| Demand surge (×1.6) | 469 / 0.9% | 468 / 2.3% | **594 / 0.3%** |
| Over-ordered batch (100 units, training max 80) | −2716 / 48.2% | −1376 / 5.7% | **−852 / 5.6%** |
| Small batch (10 units) | 172 / 0% | 172 / 0% | 173 / 0% |

*(profit EGP per batch / waste)*

The agent generalizes to batch sizes outside its training range and to demand surges. Under a demand collapse it still earns the most, but it **wastes more than the pacing rule**. A ×0.5 level is far in the tail of the training distribution (about 0.3% probability), so the agent responds too slowly and its discounts are not deep enough.

### 6.6 Failure analysis

- The agent loses to the pacing rule in 69 of 600 test batches (11.5%). The worst cases are large meat batches with ordinary demand, where the agent discounted a little too early (−1123 vs −775 EGP), and medium meat batches with strong demand, where it gave away 200-300 EGP of margin that the rule kept.
- On weak-demand days (M < 0.75) its waste rises from 1.2% to 3.2%.
- It changes the price 6.4 times per batch on average, versus 1.6 for stickers. That is fine with electronic shelf labels but costly with paper stickers. A version limited to 2-3 price changes per day is our next step.
- The demand model is a calibrated simulator. Absolute EGP figures depend on its parameters; the ranking of policies is the claim we make, and a store pilot must confirm it.

## 7. Innovator perspective: from prototype to product

**Who has the problem:** fresh-department and store managers at Egyptian and Gulf supermarket chains. **What they do today:** manual stickers or fixed chain-wide markdown schedules; unsold food is binned or donated. **Why RL:** the agent conditions on stock, time and live traffic and plans over the remaining shelf life, which fixed rules cannot do. In simulation it recovers 83.7% of full-price revenue, versus 73.8% with stickers.

**Business case (assumptions):** at about 40 perishable batches per day per store, the simulated gain over stickers (+514 EGP per batch) would be about 7.5 M EGP per store per year. That figure is an upper bound to test in a pilot, not a forecast.

**Scaling requires** hourly POS data to refit the demand model per store, POS/ERP integration, electronic shelf labels (or limited daily price changes), manager override and discount caps, and an 8-week single-store A/B pilot. The feasibility memo covers this in full.

**Prototype:** `docker run -p 8501:8501 <image> demo` opens a store-manager dashboard. It can simulate a batch under any policy, or recommend this hour's discount from the current shelf state.

## 8. Reproducibility and engineering

- One command: `docker run --rm reem21/dsai402-2627-freshprice:final` loads the saved models and runs the full evaluation in about 40 seconds on one CPU thread. No GPU and no training are needed.
- Fixed seeds for test, validation and training; `torch.set_num_threads(1)`; all 60+ Python packages pinned (`requirements.lock`); base image pinned to `python:3.10.14-slim-bookworm`.
- 13 unit tests (`docker run ... test`) cover the Gymnasium API check, the reward example (−56 and −456), the identity between summed reward and batch profit, determinism, and agent validity.
- Inference cost: 0.17 ms per decision, 38k parameters. Pricing every perishable SKU in a store every hour costs well under a second of CPU.

## 9. Conclusion

RL is a good fit for perishable markdown pricing. With a reward that charges the true cost of waste, PPO learns a stock- and traffic-aware markdown policy. In simulation it cuts waste from 13.8% (today's stickers) to 1.0% while turning a loss into a profit, and it beats a tuned inventory-aware rule in 79% of batches. A DQN agent trained the same way reaches 201 EGP and 0.8% waste, so the result holds across algorithms; PPO earns more and changes prices half as often. Its weak spots are demand collapses and frequent price changes. The next steps are real POS data, a cap on daily price changes, and a model of customers who wait for discounts.

## References

1. UNEP (2024). *Food Waste Index Report 2024*. United Nations Environment Programme.
2. Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
3. Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518, 529-533.
4. Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR* 22(268).
5. Towers, M. et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032.
6. Gallego, G. & van Ryzin, G. (1994). Optimal dynamic pricing of inventories with stochastic demand over finite horizons. *Management Science* 40(8).
7. Sutton, R. & Barto, A. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.

## Appendix A: Mentor comment

*(Paste the mentor's signed verification note or email here. Template: `docs/06_mentor_feedback_and_verification.md`, section C.)*

## Appendix B: Team contributions

| Member | Main contributions |
|---|---|
| Reem Ehab | Problem and domain research, baselines, feasibility memo and business case, dashboard prototype |
| Tasneem Ashraf | MDP formulation, reward design and ablation, robustness and failure analysis, scaling plan |
| Abdalrahman Khaled | Agent training, evaluation, Docker image, live demo |

*(Edit to match who actually did what.)*
