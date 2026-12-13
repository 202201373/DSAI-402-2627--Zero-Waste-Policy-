# Week 7: MDP Specification, Environment and Non-RL Baselines

Code: `freshprice/env.py` (`PerishablePricingEnv`, Gymnasium 0.29 API, passes `gymnasium.utils.env_checker.check_env`).

## 1. Episode

One episode is one batch of one product, from the moment it is shelved (08:00 on a random weekday) until it sells out or expires. The store is open 15 hours a day (08:00 to 23:00), and the agent makes one decision per open hour.

| Category | Price (EGP) | Cost (EGP) | Disposal (EGP/unit) | Shelf life | Decisions per episode | Break-even discount |
|---|---|---|---|---|---|---|
| Bakery | 30 | 20 | 3 | 2 days | 30 | 33% |
| Meat (proposal numbers) | 130 | 100 | 20 | 3 days | 45 | 23% |
| Produce | 40 | 28 | 5 | 4 days | 60 | 30% |

Batch size is drawn uniformly from 20 to 80 units.

## 2. State (observation), 14 numbers in [-1, 1]

| # | Feature | Why the agent needs it |
|---|---|---|
| 0 | units on shelf / 100 | absolute stock level |
| 1 | units on shelf / batch size | share of the batch still unsold |
| 2 | open hours to expiry / 60 | absolute time left |
| 3 | open hours to expiry / shelf life | share of shelf life left |
| 4-5 | sin, cos of hour of day | evening peaks vs quiet mornings |
| 6 | weekday traffic factor - 1 | Thursday and Friday are busier |
| 7 | foot-traffic index (smoothed actual / expected shoppers, capped at 3) / 3 | real-time signal of whether today is slow or busy |
| 8 | units sold last hour / 20 | recent sales |
| 9 | current discount | price customers see now |
| 10 | break-even discount (1 - cost/price) | where selling starts to lose money |
| 11-13 | one-hot product category | category-specific behaviour |

The day's overall demand level (multiplier ~ LogNormal(0, 0.25)) is **hidden**. The agent has to infer it from the foot-traffic index and recent sales, which makes this a partially observed problem.

## 3. Action

`Discrete(8)`: discount ∈ {0, 10, 20, 30, 40, 50, 60, 70}% applied for the next open hour. We assume electronic shelf labels (or a staff relabel) so the price can change every hour.

## 4. Transition (demand model)

For hour *t* of a batch shelved on weekday *d0*:

- Shoppers interested in the category: `A_t ~ Poisson(base_traffic × hourly_profile[hour] × weekday_factor[day] × M)`, where *M* is the hidden demand multiplier.
- Purchase probability: `p_t = sigmoid(u0 + β·discount − γ·age_t)`, where `age_t = t / shelf_hours`. Customers respond to price (β) and avoid items near expiry (γ).
- Units sold: `S_t = min(stock_t, Binomial(A_t, p_t))`; then `stock_{t+1} = stock_t − S_t`.
- The episode ends when stock reaches 0, or at expiry (`t = shelf_hours`), when every remaining unit is counted as expired.

Parameters (`freshprice/config.py`) were chosen so that without discounts about 35-40% of a batch expires. That matches the order of magnitude managers describe for over-ordered fresh items. The mentor review covers these values.

## 5. Reward

With price *P*, cost *c*, disposal *w* and discount *δ_t*:

```
r_t = (P·(1 − δ_t) − c) · S_t                      every hour
r_T = r_T − (c + w) · expired                      at expiry   (reward_mode="profit", default)
r_T = r_T − w · expired                            at expiry   (reward_mode="proposal", ablation)
```

The default reward sums **exactly** to the batch profit, `revenue − c·batch_size − w·expired` (unit-tested). The purchase cost is already paid when the batch arrives, so an expired unit loses *c + w*, not just *w*. Example (proposal numbers): 6 packs sold at 104 EGP and 4 expired gives reward 24 − 4·120 = −456 under the profit reward and 24 − 4·20 = −56 under the proposal reward. For PPO training the reward is divided by 10 × price, so that categories with different price levels have similar reward scales.

Discount factor γ = 0.995. Episodes are short (at most 60 steps) and the business cares about total batch profit, so we use almost no discounting.

## 6. Non-RL baselines (`freshprice/baselines.py`)

1. **No discount.** Full price until expiry.
2. **Sticker schedule.** 30% off during the last selling day, 50% in the last 5 open hours (common store practice).
3. **Sell-through pacing rule.** Raise the discount by 10 points whenever the share of stock left exceeds the share of shelf life left by more than 10 points; lower it when stock is well ahead of schedule.
4. **Best static discount (tuned).** One constant discount per category, chosen by grid search on 200 validation batches per category (seeds 50000+).

Baseline results on the test set are printed by the default container command (section 1 of the output) and reported in the final report.

## 7. Evaluation protocol

- Training seeds 0, 1, 2. Validation episodes use seeds 20000+ (for model selection and training curves). Test episodes use seeds 100000+, 200 per category (600 total), and are never seen during training.
- Every policy is evaluated using matched initial conditions and random seeds (`env.reset(seed=seed+i)` matches batch size, starting weekday, and hidden demand level $M$ across policies). Because `env.step()` draws policy-dependent purchase realizations (`Binomial(arrivals, p_buy)`) from the same per-episode RNG stream, subsequent hourly draws can diverge after `t = 0`. Comparisons use paired differences over the 600 matched test seeds.
- Metrics: profit per batch, mean per-batch waste rate, unit-weighted total waste rate (`total_expired / total_units`), sell-through, revenue recovery (revenue ÷ full-price value), average discount on sold units, and price changes per batch.
