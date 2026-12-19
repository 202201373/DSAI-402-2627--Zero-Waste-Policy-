# Project Proposal (Week 4): FreshPrice: Dynamic Discounting to Reduce Food Waste in Supermarkets

**Course:** DSAI 402, Reinforcement Learning, 2026/27 · **Track:** Engineer / Entrepreneur · **Team name:** freshprice

## 1. Team

| Name | Student ID |
|---|---|
| Reem Ehab | 202201373 |
| Tasneem Ashraf | 202201573 |
| Abdalrahman Khaled | 202201655 |

## 2. Problem

Supermarkets receive perishable goods (fresh meat, bakery, fruit and vegetables) in batches that must be sold within a few days. Every open hour the store decides what price the batch carries. If the price stays high, units expire and are thrown away: the store loses the purchase cost, pays for disposal, and the food is wasted. If the store cuts the price too early or too deeply, it sells stock it could have sold at full price and gives away margin.

**Why this is a sequential decision problem.** At each hour the store picks a discount. That discount changes how many units sell this hour, which changes how much stock is left, which changes which discounts make sense in every later hour. A decision now affects every later state (stock left, time left, the price customers have already seen). The best action depends on the whole remaining path: 30 units left with 40 hours to go calls for a different price than 30 units left with 4 hours to go, or 30 units on a slow Tuesday versus a busy Friday evening.

**Why a one-time prediction or a fixed rule is not enough.**

- *Demand forecasting alone* says how much would sell at a given price. It does not say when to discount. Turning a forecast into an hourly price plan means planning over the remaining shelf life, and the plan has to change as actual sales come in.
- *Fixed markdown rules* (what most stores do today, for example "30% off on the last day, 50% in the final hours") ignore how much stock is left and how busy the store is. They discount a nearly sold-out batch as much as an over-ordered one, and they discount too late when demand is weak.
- *Hand-tuned dynamic rules* need a person to pick thresholds for every product type, and those thresholds stop working when demand changes.

An RL agent learns a policy that maps the current situation (stock, hours to expiry, time of day, weekday, observed foot traffic, current price) to a discount. It optimizes the total outcome of the batch, not the outcome of one hour.

## 3. Domain

**Field:** grocery retail operations and revenue management (business/supply chain), not data science.

**Who faces the problem:** fresh-department managers and store managers in supermarket chains and hypermarkets. In Egypt that includes Carrefour, Spinneys, Seoudi, Metro, Kazyon, Oscar, and Hyper One, plus independent markets. Today a staff member walks the aisles near closing time and puts discount stickers on items close to expiry, based on experience.

**Why it matters to them:**

- Fresh categories carry thin margins. Meat in our example earns 30 EGP on a 130 EGP pack, so 1 expired pack wipes out the margin of about 4 sold packs.
- Waste is a direct cost: purchase cost plus disposal, plus staff time spent on manual markdowns.
- UNEP's *Food Waste Index Report 2024* estimates that about 1.05 billion tonnes of food were wasted worldwide in 2022, about 131 million tonnes of it in retail. Chains are under growing pressure to report and cut that waste.

## 4. Mentor

- **Name:** Omar Khaled Rady
- **Affiliation:** Faculty of Commerce and Business Administration, Helwan University (senior student, business major)
- **Role:** validates the business problem and the cost and price assumptions, sanity-checks the reward function (what counts as a loss to the store), and gives feedback at the week-10 and week-14 checkpoints. He will also confirm that the agent's output makes sense to a retail practitioner.
- **Written agreement:** an email from the mentor is attached in Appendix A (template in `docs/05_mentor_agreement_email.md`). It states that he agrees to check the problem and the reward and to give feedback in weeks 10 and 14.

> Note for the team: the rubric asks for a mentor who works in the problem's field. To make this criterion stronger, ask Omar to bring in input from a supermarket or retail contact (for example, a fresh-department or store manager), or add that person as a co-mentor.

## 5. Track: Innovator / Entrepreneur

**Why this track.** The core question is commercial: can an RL pricing engine recover more revenue and cut waste enough for a supermarket chain to adopt it? Answering that needs a working prototype plus a clear account of who has the problem, what they do today, why RL helps, and what scaling would take. That is exactly what the Innovator track evaluates.

- **Who has the problem:** fresh-department and store managers in supermarket chains (Section 3).
- **What they do today:** fixed markdown stickers applied by hand near expiry. Some chains use a fixed schedule; most rely on staff judgement.

**Deliverables:** (1) a working prototype: a Gymnasium environment, a trained RL agent, non-RL baselines and an interactive store-manager dashboard, packaged as a Docker image; (2) a 15-minute pitch presentation; (3) a feasibility memo covering the market, current practice, why RL, business case and scaling requirements.

## 6. RL formulation (summary; full specification in week 7)

- **Episode:** one batch of one product, from shelving at 08:00 to expiry. Bakery lasts 2 days, meat 3 days and produce 4 days, with 15 open hours per day.
- **State:** stock left, hours to expiry, hour of day, weekday, observed foot traffic, units sold last hour, current discount, product type, break-even discount.
- **Action:** the discount for the next hour, one of {0, 10, 20, ..., 70}%.
- **Transition:** shoppers arrive at random (more at evening peaks and on Thursday/Friday); each buys with a probability that rises with the discount and falls as the product ages.
- **Reward:** margin from units sold each hour, minus the loss on units still unsold at expiry.

### Example of the reward (from our original idea)

10 packs, price 130 EGP, cost 100 EGP, 20% discount gives a selling price of 104 EGP; 6 packs sold; 4 expire; disposal 20 EGP per pack.

- Margin from sales: (104 - 100) × 6 = 24 EGP
- Simplified proposal reward (disposal only): r = 24 - 4 × 20 = **-56**
- Full-profit reward (an expired pack also loses its 100 EGP purchase cost): r = 24 - 4 × (100 + 20) = **-456**

We ask the mentor to confirm which loss the store actually experiences. In week 10 we will compare both rewards as an ablation.

## 7. Baselines and evaluation plan

- **Non-RL baselines:** (a) never discount, (b) fixed sticker schedule (30% on the last day, 50% in the final 5 hours), (c) an inventory-aware sell-through pacing rule, (d) the best constant discount per product, tuned by grid search.
- **Metrics:** profit per batch (EGP), waste rate (% of units expired), revenue recovery (% of full-price value), average discount and number of price changes. We will run 3 training seeds and use fixed held-out test seeds.
- **Honest evaluation:** stress tests (demand collapse, demand surge, over-ordered batch) and an analysis of the batches where the agent loses to the best rule.

## 8. Timeline

| Week | Deliverable |
|---|---|
| 4 | This proposal and the signed mentor agreement |
| 7 | MDP specification, Gymnasium environment, non-RL baseline results |
| 10 | Trained PPO agent, training curves, mentor verification of reward and behaviour |
| 14 | Final report, feasibility memo, pitch, mentor comment; Docker image `dsai402-2627-freshprice:final` |

## Appendix A: Mentor agreement
Mail: Okao3238@gmail.com

I, Omar Khaled Rady (Faculty of Commerce and Business Administration, Helwan University), mentored the team of  Reem Ehab, Tasneem Ashraf, and Abdalrahman Khaled.
On [12/12/2026], I watched the team run their Docker container (reem21/dsai402-2627-freshprice: final). I saw the evaluation results and the store-manager dashboard.
At the week-10 checkpoint, I reviewed the reward. I agreed that an expired pack should count as a loss of its full purchase cost plus the disposal cost, not only a 20 EGP penalty. The team then made this full-profit reward the main reward.
The agent's behaviour is reasonable for supermarket retail. It keeps the full price while stock is selling on schedule and discounts earlier and deeper when stock is high and expiry is close. It discounts below cost only when the alternative is throwing the product away. On the test batches, it earned more and wasted less food than the fixed sticker rule stores use today (about 1% waste versus 14%).
One limitation: the results come from a simulator, not real store sales data. Before a real store uses it, it should be tested on actual point-of-sale data from one store, with a manager able to override the price.
Overall, I find the output reasonable for the retail domain.
Signature: Omar  Date: 12/12/2026

