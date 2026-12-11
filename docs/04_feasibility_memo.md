# Feasibility Memo: FreshPrice, RL Markdown Pricing for Perishable Groceries

**Team FreshPrice ** (Reem Ehab, Tasneem Ashraf, Abdalrahman Khaled) · Innovator track · Mentor: Omar Khaled Rady (Business, Helwan University)

## 1. Who has this problem

| Stakeholder | Pain |
|---|---|
| Fresh-department manager (meat, bakery, produce) | Must decide every day which items to mark down and by how much; is judged on both sales and shrink (waste) |
| Store manager / chain operations | Fresh categories drive store traffic but have thin margins; waste directly cuts store profit |
| Sustainability / ESG teams at chains | Under pressure to report and cut food waste |
| Shoppers | Want fresh food at fair prices; price-sensitive shoppers welcome predictable discounts |

Target customers in Egypt: modern grocery chains such as Carrefour (Majid Al Futtaim), Spinneys, Seoudi, Metro Markets, Kazyon, Oscar, Hyper One and Gourmet, then regional chains in the Gulf with the same store formats. Independent markets are a later segment through a lighter mobile version.

## 2. What they do today

1. **Manual markdown stickers.** Near closing time, or on the day before expiry, a staff member walks the shelves and puts on stickers (for example 25-30% off), then deeper ones on the last day. The decision is based on experience and is rarely written down.
2. **Fixed chain-wide markdown schedules.** The same percentage at the same time before expiry, whatever the stock or traffic.
3. **Write-off and donation.** Unsold items are binned, sent to staff or donated, which recovers little value.
4. **Ordering tools.** Some chains use forecasting to order less. That reduces the problem but does not remove it, because demand on any given day is uncertain.

In our simulator, today's sticker practice throws away **{{sticker_waste}}** of units and earns **{{sticker_profit}} EGP** per batch on average. A tuned inventory-aware rule gets to **{{pacing_waste}}** waste and **{{pacing_profit}} EGP**.

## 3. Why RL

Markdown pricing is a sequential decision problem under uncertainty. Each hour's price changes the stock left for every later hour, and the cost of a wrong decision only shows up at expiry. A forecast predicts what would sell at a price; it does not choose the price path. A rule needs hand-tuned thresholds for every product and breaks when demand shifts. The RL agent learns a single policy from stock, time to expiry, hour, weekday and live foot traffic. On 600 held-out test batches it earns **{{rl_profit}} EGP per batch** (mean of 3 training seeds, ± {{rl_std}}) and wastes **{{rl_waste}}** of units. That is **+{{gain}} EGP per batch** over the best non-RL rule, with the RL agent better in {{win}} of batches.

What RL adds compared with the best rule:

- It holds full price while a batch is on track to sell out, which keeps margin.
- It discounts earlier and deeper when stock is high relative to time left, or when traffic is weak, which avoids waste.
- It uses predictable peaks (evenings, Thursday and Friday).

## 4. Business case (assumptions clearly marked)

| Item | Value | Source / assumption |
|---|---|---|
| Gain per batch vs best rule | {{gain}} EGP | simulator, test set |
| Gain per batch vs sticker practice | {{gain_sticker}} EGP | simulator, test set |
| Perishable batches per store per day | 40 | assumption (meat, bakery and produce SKUs in a mid-size supermarket) |
| Annual gain per store vs stickers | ≈ {{annual_sticker}} M EGP | 40 × 365 × gain vs stickers |
| Units saved from the bin per store per year vs stickers | ≈ {{units_saved}} | simulator waste difference × 40 × 365 |
| Price to the chain | 10-20% of the measured gain, as a monthly SaaS fee per store | assumption |

The simulator is calibrated, not fitted to real point-of-sale data, so these figures are hypotheses to test in a pilot, not promises.

## 5. Competitors and differentiation

- **Wasteless** (Israel/EU): AI dynamic markdowns for perishables with electronic shelf labels. Closest competitor; not present in Egypt.
- **Afresh** (US): AI ordering for fresh departments. Complementary; it reduces over-ordering but does not set markdowns.
- **Too Good To Go, Flashfood**: consumer apps that sell surplus food at the end of the day. Recover some value after the decision, rather than optimizing the price path.
- **Electronic shelf label vendors** (VusionGroup/SES-imagotag, Hanshow, Pricer): provide the hardware for hourly price changes and are potential channel partners.

Our angle: a lightweight, local-market product (EGP pricing, Egyptian traffic patterns such as busy Thursday and Friday) that starts as manager prompts ("put 30% on the minced beef now") and needs no electronic labels at first.

## 6. What scaling requires

1. **Data.** Hourly POS sales, markdown history and receiving dates per SKU from a partner store, to refit the demand model (arrivals, price sensitivity, freshness sensitivity) per store and category.
2. **Integration.** A read-only POS/ERP feed in, and recommendations out (dashboard and mobile prompts first, later an electronic shelf label API), with manager override and discount caps.
3. **Pilot design.** One store, 2 categories (meat and bakery), 8 weeks, alternating weeks or matched stores against current sticker practice. Measure waste in kg, gross margin and staff time.
4. **Model.** One shared policy across SKUs conditioned on product features; retrained monthly; offline RL from logged data when it is available.
5. **Operations.** If labels are manual, limit price changes to 2-3 fixed times per day (an action-space constraint in the environment).
6. **Risks.** Strategic customers who learn to wait for discounts (to model in the next version), brand perception of deep discounts, label cost, and data-sharing agreements.

## 7. Go / no-go criteria for a pilot

- At least 30% less waste (kg) than sticker practice in pilot categories, with no fall in gross margin.
- Store staff follow at least 80% of recommendations (usability).
- Payback of label or integration costs within 12 months.
