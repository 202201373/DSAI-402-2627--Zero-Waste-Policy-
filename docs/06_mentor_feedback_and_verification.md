# Mentor Checkpoints and Final Verification

## A. Week-10 checkpoint: reward and behaviour review (fill in during the meeting)

Show the mentor: the reward example (−56 vs −456), the training curves, the policy map (`results/figures/policy_map.png`), and the example meat batch (`results/figures/example_episode.png`).

| Question for the mentor | Mentor answer |
|---|---|
| Is an expired pack's true loss to the store its purchase cost + disposal (full-profit reward), or only disposal? | purchase cost + disposal. The purchased pack was already paid for, and disposal adds a further cost. This is the full-profit reward used by the deployed agents. |
| Are the prices, costs, and shelf lives realistic for an Egyptian supermarket? | Reasonable as illustrative planning assumptions, but not validated as observed Egyptian point-of-sale data. A pilot should replace the constants with local purchase prices, disposal fees and shelf lives.|
| Is a 70% maximum discount acceptable, or should the cap be lower (brand image)? | Retain 70% as an upper bound for the short shelf-life model, while applying it only near expiry or under weak demand. A chain should be able to lower the cap for brand, category or SKU policy |
| Do the agent's price changes per batch look acceptable operationally (sticker labour vs electronic labels)? | Frequent changes need electronic shelf labels or an approved POS integration. The deployed agent averages 6.4 price changes per batch versus 1.6 for the sticker schedule, so manual sticker operations need a practical limit or batching rule.|
| Does discounting more on weak-traffic days and at evening peaks match store experience? | Directionally, yes. The model uses lower traffic early in the day and higher traffic in evening peaks, with Thursday/Friday as the busiest simulated periods. Real store validation is required. |
| Anything the agent does that a store manager would never do? | No clearly disallowed action should be deployed automatically without policy review. Guardrails should include a lower maximum discount, minimum label duration, and manager overrides|

Changes made after this checkpoint: 
Adopted full-profit reward: purchase cost plus disposal at expiry.
Retained proposal reward only as an ablation.
Retained the 0–70% action set and made the cap configurable.
Added operational price-change metrics and dashboard controls.
Added fixed-seed held-out evaluation against documented baselines.

## B. Week-14 checkpoint: final system

| Question | Mentor answer |
|---|---|
| Is the comparison against the sticker schedule a fair picture of what stores do today? | It represents a common documented practice—30% on the last selling day and 50% in the final five hours—but does not represent every store. A pilot should replace it with the chain's exact process.  |
| Is the dashboard usable by a fresh-department manager? |usable as a prototype for decision review. A pilot should add role-based approval, POS/SKU integration, alerts, and overrides. |
| What would a chain need to see before piloting this? | real SKU/store data, safety and discount-policy review, confirmed costs and shelf lives, an A/B pilot protocol, manager overrides, label/POS integration and several weeks of out-of-sample evaluation|

## C. Final verification note (submit with the final report)

> I, Omar Khaled Rady (Faculty of Commerce and Business Administration, Helwan University), watched the team's container `dsai402-2627-freshprice: final` on 12 December 2026, together with the team at the demo.
>
> I saw the evaluation output: profit per batch, waste rate and discount behaviour compared with the fixed sticker schedule and the other rules, plus the store-manager dashboard.
>
> In my view the agent's output is **partly reasonable** for supermarket retail, because its dynamic discounts reduce simulated waste and increase batch profit compared with the documented sticker schedule and the other pricing rules, and its behaviour is broadly consistent with discounting more as stock becomes urgent and demand weakens.
>
> Main reservations: the evaluation is based on a calibrated simulator rather than real store transactions, the Egyptian prices, costs and shelf lives should be validated against actual SKUs and local disposal costs, and frequent price changes require electronic labels or an agreed manual-sticker workflow. The 70% maximum discount, brand impact and any regulatory or policy restrictions should be reviewed before real-store deployment.
>
> Signature: Omar Date: 12/12/2026

Alternatively, the mentor emails the instructor directly with the same content, or confirms it live at the demo. A short written comment is required in all cases.
