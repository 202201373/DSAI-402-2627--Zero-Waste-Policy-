# Feasibility Memo: FreshPrice, RL Markdown Pricing for Perishable Groceries

Team FreshPrice (Reem Ehab, Tasneem Ashraf, Abdalrahman Khaled) · Innovator track · Mentor: Omar Khaled Rady (Faculty of Commerce and Business Administration, Helwan University)

> **Evidence boundary:** All quantitative profit, waste, and unit-saving figures in this memo come from our calibrated Gymnasium simulator (`600` held-out test batches across bakery, meat, and produce; `30,504` total received units). Real supermarket point-of-sale (POS) data has not yet been collected, so store-level projections are illustrative simulation scenarios to test in an 8-week pilot rather than verified financial forecasts.

## 1. The Supermarket Food Waste Problem and Target Customers

| Stakeholder | Pain |
|---|---|
| Fresh-department manager (meat, bakery, produce) | Must decide every day which batches to mark down and by how much; evaluated on both sales revenue and shrink (waste) |
| Store manager / chain operations | Fresh categories drive store traffic but carry thin margins (for example, meat at 130 EGP price vs. 100 EGP purchase cost and 20 EGP disposal fee means 1 expired pack loses 120 EGP, wiping out the margin of 4 packs sold at full price) |
| Sustainability / ESG teams at chains | Under growing corporate and public pressure to measure and cut retail food waste |
| Shoppers | Want fresh food at fair prices; price-sensitive shoppers welcome predictable discounts |

**Target customers:** Modern grocery chains in Egypt—such as Carrefour (Majid Al Futtaim), Spinneys, Seoudi, Metro Markets, Kazyon, Oscar, Hyper One, and Gourmet—followed by regional chains in the Gulf with similar hypermarket/supermarket formats. Independent grocers are a secondary segment addressed later through a lighter mobile-prompt workflow.

## 2. Current Markdown Pricing Practices

1. **Manual markdown stickers.** Near closing time or on the final selling day, staff walk the aisles and apply fixed stickers (commonly 25–30% off, then 50% in the final hours) based on experience rather than live inventory or traffic.
2. **Fixed chain-wide markdown schedules.** The same discount percentage is applied at the same hours before expiry regardless of how many units remain or whether store traffic is slow or busy.
3. **Write-off and donation.** Unsold items at expiry are binned (incurring purchase + disposal cost), diverted to staff, or donated with little margin recovery.
4. **Demand-based ordering tools.** Ordering tools reduce over-supply upstream, but cannot eliminate daily demand uncertainty once stock is already on the shelf.

In our calibrated simulator (600 held-out test batches, 30,504 received units), current fixed sticker practice (30% on the last selling day, 50% in the final 5 hours) produces **13.8%** mean per-batch waste (**17.86%** unit-weighted waste; 5,447 expired units) and **−291.3 EGP** mean profit per batch (because upfront batch cost is charged at shelving). A tuned inventory-aware sell-through pacing rule reduces mean per-batch waste to **3.7%** (**4.03%** unit-weighted waste; 1,228 expired units) and **−34.9 EGP** mean profit per batch.

## 3. Why Reinforcement Learning and FreshPrice's Value Proposition

Markdown pricing is a sequential decision problem under uncertainty (formally an MDP at the simulator level, and partially observable from the agent's perspective because daily demand intensity is hidden). Each hour's discount changes remaining inventory for every subsequent hour, and the cost of under-discounting is realized only at expiry. A one-time demand forecast estimates sales at a candidate price rather than choosing a dynamic price path, and fixed heuristic rules require manual per-product tuning and degrade when demand shifts.

**FreshPrice's value proposition:** A single learned PPO pricing policy conditioned on remaining inventory, hours to expiry, time of day, weekday, smoothed live foot-traffic index, recent sales, current discount, break-even discount, and category. Across 3 training seeds on the 600 held-out test batches, PPO earns **218.1 EGP per batch** (± **5.0 EGP** across seeds) with **1.00%** mean per-batch waste (**1.33%** mean unit-weighted waste). The deployed checkpoint (`ppo_profit_seed0.zip`, selected on validation seeds 20000+) earns **222.4 EGP per batch** with **1.15%** mean per-batch waste (**1.53%** unit-weighted waste; 466 expired units), delivering **+257.3 EGP per batch** (95% CI ± 29.4 EGP) over the sell-through pacing rule and beating it in **79.0%** of batches (losing in **11.5%**).

Compared with the pacing rule, the trained RL policy:

- Holds full price while a batch is on track to sell out, protecting gross margin.
- Discounts earlier and deeper when remaining stock is high relative to remaining shelf life or when foot traffic is weak.
- Exploits predictable demand peaks (evenings and busy Thursday/Friday shopping windows in Egypt).

## 4. Illustrative Business Case and Proposed SaaS Model

| Item | Value | Source / assumption |
|---|---|---|
| Simulated gain per batch vs. sell-through pacing rule | +257.3 EGP | Simulator test set (deployed PPO seed 0: +222.4 vs. pacing: −34.9 EGP) |
| Simulated gain per batch vs. sticker schedule | +513.7 EGP | Simulator test set (deployed PPO seed 0: +222.4 vs. stickers: −291.3 EGP) |
| Perishable batches per store per day | 40 | Illustrative assumption for meat, bakery, and produce SKUs in a mid-size supermarket |
| Illustrative annual gain per store vs. stickers | ≈ 7.50 M EGP | 40 × 365 × 513.67 EGP (vs. pacing rule: ≈ 3.76 M EGP/year) |
| Illustrative units saved per store per year vs. stickers | ≈ 121,204 units | (5,447 − 466) / 600 = 8.30 units/batch × 40 × 365 (vs. pacing: ≈ 18,542 units/year) |
| Proposed SaaS revenue model | Monthly per-store fee (target 10–20% of measured incremental margin) | Commercial hypothesis to validate during pilot contracting |

Because the demand model is calibrated rather than fitted to historical store POS logs, these annual EGP and unit projections are illustrative simulation benchmarks—not verified financial forecasts.

## 5. Competitors and Alternatives

- **Wasteless** (Israel/EU): AI dynamic markdown pricing integrated with electronic shelf labels (ESLs); closest functional peer, without an established local presence in Egyptian grocery chains.
- **Afresh** (US): AI fresh-department ordering and replenishment; complementary upstream tool, does not automate hourly shelf markdowns.
- **Too Good To Go / Flashfood**: Consumer-facing surplus-food marketplaces for end-of-day clearance; recover partial value after waste occurs rather than optimizing the in-store price path.
- **Electronic shelf label (ESL) vendors** (such as VusionGroup/SES-imagotag, Hanshow, Pricer): Provide automated shelf-display hardware required for hourly price updates and represent potential channel partners.

FreshPrice's local differentiation is lightweight EGP-calibrated pricing incorporating Egyptian weekly traffic patterns (Thursday/Friday peaks) that can start with manager dashboard/mobile prompts before full ESL hardware rollout.

## 6. Integration, Hardware, Operational Costs, and Controls

- **POS and ERP integration:** Requires a read-only feed of hourly SKU sales, receiving dates/quantities, and current markdown prices into FreshPrice, and an outbound price-recommendation feed (dashboard/mobile prompt initially, or ESL API in automated stores).
- **Electronic shelf label (ESL) requirements:** Automated hourly price updates require ESL infrastructure (the deployed PPO policy averages 6.4 price changes per batch, and DQN averages 11.4). Stores without ESLs rely on manual sticker relabeling, which makes hourly changes operationally impractical; for non-ESL stores, price updates must be constrained to 2–3 fixed relabel windows per day.
- **Operational costs and limitations:** Deployment incurs upfront POS/ERP integration engineering, monthly model monitoring/retraining compute (lightweight CPU inference at < 1 ms per decision), staff time when relabeling manually, and ESL capital/maintenance costs if automated labels are installed.
- **Manager override and discount controls:** Store and department managers retain override authority over every recommendation, configurable category-level minimum margin / maximum discount caps (preventing unacceptable deep-discount brand effects), and explicit warnings whenever a recommended price falls below purchase cost.

## 7. Scaling Requirements and Eight-Week Pilot Plan

1. **Historical POS calibration:** Collect hourly POS sales, receiving quantities, and historical markdown logs per SKU from a partner store to replace calibrated simulator parameters with store-fitted demand curves.
2. **Eight-week single-store pilot:** Run an 8-week controlled trial in one store across 2 high-impact categories (meat and bakery), using alternating weeks or matched control/treatment SKUs against existing sticker practice, tracking waste in kg and units, gross margin, and staff relabeling time.
3. **Scaling architecture:** Train a shared feature-conditioned policy across SKUs with monthly offline retraining from logged store outcomes and manager overrides, exposed via a lightweight containerized microservice (`docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo`, host browser at `http://localhost:8501`).

### Pilot Success Criteria (Go / No-Go)

- At least **30% reduction in food waste (kg)** in pilot categories relative to current sticker practice without reducing gross margin.
- Store staff accept or execute at least **80%** of system markdown recommendations (operational usability).
- Projected payback of integration and any label/hardware costs within **12 months** based on measured store margin gain.

## 8. Commercial Risks and Future Improvements

- **Commercial risks:** Strategic shopper behavior (customers learning to delay purchases until discount hours), brand perception risk from deep markdowns near cost, ESL capital cost barriers in mid-tier chains, POS data-access/privacy approvals, and poor generalization under severe sustained low demand (`0.5×` shoppers, where PPO incurs `9.1%` waste vs. `5.4%` for pacing).
- **Future improvements:** Constrain the action space / change frequency for manual-sticker stores (2–3 updates/day), model strategic customer waiting behavior, implement strict common-random-number stream separation in simulator evaluation, add demand-regime change detection for sustained low-demand shifts, and extend single-batch pricing to multi-batch shelf cannibalization once store POS data is available.
