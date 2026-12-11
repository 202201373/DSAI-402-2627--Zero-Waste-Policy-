"""Generate docs/FreshPrice_Slides.pptx from results/eval_results.json and results/figures/."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
R = json.loads((ROOT / "results" / "eval_results.json").read_text())
GREEN = RGBColor(0x1B, 0x7F, 0x5A)
DARK = RGBColor(0x1D, 0x23, 0x29)
GREY = RGBColor(0x5F, 0x6B, 0x76)
IMAGE = "reem21/dsai402-2627-freshprice:final"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
ov = R["overall"]
rl_keys = [k for k in ov if k.startswith("RL PPO")]
dep = R["deployed_vs_best_baseline"]
sticker = ov["Sticker schedule (30%/50%)"]
pacing = ov["Sell-through pacing rule"]
rl_waste = sum(ov[k]["waste_rate"] for k in rl_keys) / len(rl_keys)
rl_profit = R["rl_seed_mean_profit"]


def text(slide, x, y, w, h, lines, size=20, color=DARK, bold_first=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = ln.startswith("- ")
        p.text = ("• " + ln[2:]) if bullet else ln
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.bold = bold_first and i == 0
        p.space_after = Pt(8)
    return tb


def slide(title, speaker=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GREEN
    bar.line.fill.background()
    t = text(s, 0.6, 0.3, 11.5, 0.9, [title], size=32, color=GREEN)
    t.text_frame.paragraphs[0].font.bold = True
    if speaker:
        text(s, 10.2, 6.95, 3.0, 0.4, [f"Speaker: {speaker}"], size=12, color=GREY)
    text(s, 0.6, 6.95, 6, 0.4, ["FreshPrice · DSAI 402 · Innovator track"], size=12, color=GREY)
    return s


def image(s, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)


def table(s, x, y, w, rows, col_w=None, size=14):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                             Inches(0.42 * len(rows)))
    tb = shp.table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.text = str(val)
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(size)
                p.font.bold = i == 0
    if col_w:
        for j, cw in enumerate(col_w):
            tb.columns[j].width = Inches(cw)
    return tb


# 1 title
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = GREEN
bg.line.fill.background()
white = RGBColor(255, 255, 255)
text(s, 0.8, 0.7, 11, 0.6, ["TRACK: INNOVATOR / ENTREPRENEUR"], size=22, color=white)
t = text(s, 0.8, 1.6, 11.5, 1.6, ["FreshPrice", "RL dynamic discounting to cut food waste in supermarkets"],
         size=44, color=white)
t.text_frame.paragraphs[1].font.size = Pt(26)
text(s, 0.8, 4.3, 11.5, 2.5, [
    "Abdalrahman Khaled (202201655) · Tasneem Ashraf (202201573) · Reem Ehab (202201373)",
    "Mentor: Omar Khaled Rady, Faculty of Commerce & Business Administration, Helwan University",
    "DSAI 402 Reinforcement Learning · 2026/27",
], size=18, color=white)

# 2 problem
s = slide("The problem: perishables expire on the shelf", "Reem")
text(s, 0.6, 1.4, 7.0, 5.2, [
    "- A supermarket receives meat, bread and vegetables in batches that last 2-4 days",
    "- Every hour it must choose a price: keep margin, or discount to sell before expiry",
    "- An expired pack loses its purchase cost and disposal cost; the food is wasted",
    "- Fresh margins are thin: meat 130 EGP price, 100 EGP cost → 1 expired pack wipes out the margin of 4 sold packs",
    "- UNEP Food Waste Index 2024: ~1.05 billion tonnes of food wasted in 2022, ~131 Mt in retail",
], size=20)
text(s, 8.0, 1.6, 4.8, 4.5, [
    "Who has this problem?",
    "Fresh-department and store managers at chains like Carrefour, Spinneys, Seoudi, Metro, Kazyon, Hyper One, and independent markets",
], size=20, bold_first=True)

# 3 today
s = slide("What stores do today, and why it falls short", "Reem")
text(s, 0.6, 1.4, 12, 5.2, [
    "- Staff walk the aisles near closing time and add discount stickers by hand",
    "- Typical rule: ~30% off on the last day, ~50% in the final hours",
    "- The rule ignores how much is left: it discounts a nearly sold-out batch as much as an over-ordered one",
    "- It ignores traffic: on a slow day it discounts too late; on a busy Friday it gives margin away",
    f"- In our simulator the sticker rule still throws away {100 * sticker['waste_rate']:.1f}% of units",
    "- Thresholds have to be hand-tuned per product and break when demand shifts",
], size=22)

# 4 why RL
s = slide("Why reinforcement learning?", "Tasneem")
text(s, 0.6, 1.4, 12, 5.2, [
    "- Sequential: today's discount changes tomorrow's stock, which changes every later decision",
    "- Delayed consequence: the cost of under-discounting only appears at expiry",
    "- Uncertain demand: the agent must infer from live foot traffic whether today is slow or busy",
    "- A one-time demand forecast says what would sell at a price, not when to discount",
    "- RL optimizes the whole batch: margin now vs. waste later, per product, per situation",
], size=22)

# 5 MDP
s = slide("MDP formulation", "Tasneem")
table(s, 0.6, 1.4, 12.1, [
    ["Element", "Definition"],
    ["Episode", "One batch from shelving (08:00) to sell-out or expiry; 15 open hours per day; bakery 2 d, meat 3 d, produce 4 d"],
    ["State (14)", "Stock (absolute and share of batch), hours to expiry, hour of day, weekday, live foot-traffic index, "
                   "units sold last hour, current discount, break-even discount, product type"],
    ["Action", "Discount for the next hour ∈ {0, 10, 20, 30, 40, 50, 60, 70}%"],
    ["Transition", "Poisson shoppers × hourly/weekday profile × hidden daily demand; buy prob. = sigmoid(u + β·discount − γ·age)"],
    ["Reward", "(price·(1−d) − cost)·sold each hour;  −(cost + disposal)·expired at expiry  → sums to batch profit"],
    ["Algorithm", "PPO (stable-baselines3), MLP 128×128, 500k steps, 3 seeds, γ = 0.995"],
], col_w=[2.2, 9.9], size=15)

# 6 reward + mentor
s = slide("Reward design, checked with our mentor", "Tasneem")
text(s, 0.6, 1.4, 6.3, 5.3, [
    "Proposal example: 10 packs, 20% off (104 EGP), 6 sold, 4 expired",
    "- Margin: (104 − 100) × 6 = 24 EGP",
    "- Proposal reward: 24 − 4 × 20 = −56",
    "- Full-profit reward: 24 − 4 × (100 + 20) = −456",
    "The store already paid 100 EGP for each expired pack, so the mentor review led us to the full-profit reward. We kept the proposal reward as an ablation.",
], size=19, bold_first=True)
ab = R.get("ablation_proposal_reward", [])
if ab:
    ab_p = sum(a["profit"] for a in ab) / len(ab)
    ab_w = sum(a["waste_rate"] for a in ab) / len(ab)
    table(s, 7.2, 1.6, 5.6, [
        ["Reward (3 seeds each)", "Profit/batch", "Waste"],
        ["Proposal (−w per expired)", f"{ab_p:.0f} EGP", f"{100 * ab_w:.1f}%"],
        ["Full profit (−(c+w))", f"{rl_profit:.0f} EGP", f"{100 * rl_waste:.1f}%"],
    ], col_w=[2.8, 1.5, 1.3], size=15)
    text(s, 7.2, 3.3, 5.6, 2, ["The proposal reward makes waste look cheap, so the agent avoids selling below cost "
                               "and lets food expire."], size=16, color=GREY)

# 7 baselines
s = slide("Non-RL baselines (same 600 test batches)", "Abdalrahman")
rows = [["Policy", "Profit/batch (EGP)", "Waste", "Revenue recovered", "Avg discount"]]
for k in [k for k in ov if not k.startswith("RL PPO")]:
    v = ov[k]
    rows.append([k, f"{v['profit']:.0f}", f"{100 * v['waste_rate']:.1f}%",
                 f"{100 * v['revenue_recovery']:.1f}%", f"{100 * v['avg_discount']:.1f}%"])
rows.append([f"RL agent, PPO (mean of {len(rl_keys)} seeds)", f"{rl_profit:.0f} ± {R['rl_seed_std_profit']:.0f}",
             f"{100 * rl_waste:.1f}%",
             f"{100 * sum(ov[k]['revenue_recovery'] for k in rl_keys) / len(rl_keys):.1f}%",
             f"{100 * sum(ov[k]['avg_discount'] for k in rl_keys) / len(rl_keys):.1f}%"])
table(s, 0.6, 1.5, 12.1, rows, col_w=[4.3, 2.3, 1.5, 2.3, 1.7], size=15)
text(s, 0.6, 5.0, 12, 1.5, [
    "No discount · Sticker schedule = today's practice · Pacing rule = inventory-aware heuristic · "
    "Best static = one discount per product tuned by grid search"], size=15, color=GREY)

# 8 training curves
s = slide("Training curves (3 seeds, validation set)", "Abdalrahman")
image(s, "training_curves.png", 0.5, 1.3, w=12.3)
text(s, 0.6, 5.9, 12, 1, ["Shaded band = min-max over seeds. The agent passes the pacing rule after roughly 40k steps "
                          "and is stable across seeds."], size=16, color=GREY)

# 9 results
s = slide("Results on held-out test batches", "Abdalrahman")
image(s, "test_results.png", 0.5, 1.3, w=8.4)
text(s, 9.1, 1.5, 3.9, 5, [
    f"Deployed agent vs best rule ({dep['baseline']}):",
    f"- +{dep['profit_gain']:.0f} EGP per batch (95% CI ±{dep['ci95']:.0f})",
    f"- better in {100 * dep['win_rate']:.0f}% of batches",
    f"- waste {100 * rl_waste:.1f}% vs {100 * sticker['waste_rate']:.1f}% with stickers",
], size=17, bold_first=True)

# 10 what it learned
s = slide("What the agent learned", "Reem")
image(s, "example_episode.png", 0.4, 1.25, h=4.6)
image(s, "policy_map.png", 7.6, 1.6, w=5.5)
text(s, 7.6, 3.9, 5.4, 2.8, [
    "- More stock left → deeper discount, earlier",
    "- Keeps full price while it is on track to sell out",
    "- Uses evening peaks and busy weekdays",
    "- Discounts below cost only when the alternative is expiry",
], size=16)

# 11 works / fails
s = slide("Where it works, and where it fails", "Tasneem")
rows = [["Scenario", "Sticker", "Pacing rule", "RL agent"]]
for title, d in R["stress"].items():
    vals = list(d.values())
    rows.append([title] + [f"{v['profit']:.0f} / {100 * v['waste_rate']:.0f}%" for v in vals])
table(s, 0.6, 1.4, 8.0, rows, col_w=[3.5, 1.5, 1.5, 1.5], size=13)
text(s, 0.6, 4.1, 8, 0.4, ["profit EGP per batch / waste %"], size=12, color=GREY)
text(s, 8.9, 1.4, 4.1, 5.4, [
    "Honest limits",
    f"- Loses to the pacing rule in {100 * dep['loss_rate']:.0f}% of test batches (mostly small batches or lucky demand)",
    "- Weak-demand days still leave some waste",
    "- Prices can change hourly → needs electronic shelf labels",
    "- Demand model is a calibrated simulator, not fitted to real POS data yet",
], size=15, bold_first=True)

# 12 demo
s = slide("Live demo: the container", "Abdalrahman")
text(s, 0.6, 1.4, 12, 5, [
    f"docker pull {IMAGE}",
    f"docker run --rm {IMAGE}",
    "→ loads the 3 trained agents and evaluates them on 600 fixed test batches (no training, CPU only, about 40 s)",
    f"docker run --rm -p 8501:8501 {IMAGE} demo",
    "→ store-manager dashboard: simulate a batch, or ask for this hour's recommended discount",
    f"Inference cost: {R['inference_ms_per_decision']:.2f} ms per decision on one CPU thread",
], size=19)

# 13 business case
s = slide("Business case", "Reem")
gain = dep["profit_gain"]
text(s, 0.6, 1.4, 12, 5.3, [
    f"- Simulated gain: +{gain:.0f} EGP per batch over the best rule, more over today's sticker practice",
    "- Assumption: a mid-size supermarket runs ~40 perishable batches per day (meat, bakery, produce SKUs)",
    f"- → about {gain * 40 * 365 / 1e6:.2f} M EGP per store per year if the simulator holds (to be validated in a pilot)",
    "- Customers: supermarket chains; revenue model: SaaS fee per store per month",
    "- Competitors abroad: Wasteless (dynamic markdowns), Afresh (fresh ordering), Too Good To Go / Flashfood (surplus apps)",
    "- Gap in Egypt: no local markdown-optimization product; stickers are still manual",
], size=19)

# 14 scaling
s = slide("What scaling would require", "Tasneem")
text(s, 0.6, 1.4, 12, 5.3, [
    "- Data: hourly POS sales + markdown history per SKU, to refit the demand model per store",
    "- Hardware: electronic shelf labels (or staff relabel prompts at fixed hours)",
    "- Integration: ERP/POS feed in, price file out; manager override and maximum-discount caps",
    "- Pilot: 1 store, 2 categories, A/B against sticker practice for 8 weeks; measure waste kg and margin",
    "- Model: one shared policy across SKUs, conditioned on product features; retrain monthly",
    "- Risks: customers waiting for discounts (strategic shoppers), brand image, label cost",
], size=19)

# 15 mentor + close
s = slide("Mentor verification and next steps", "Abdalrahman")
text(s, 0.6, 1.4, 12, 5.3, [
    "- Mentor: Omar Khaled Rady (Business, Helwan University) reviewed the problem, the costs and the reward (weeks 10 and 14)",
    "- Mentor comment: see final report appendix / verification note",
    "- Next: real POS data from a partner store, strategic-customer behaviour, multi-batch shelves",
    "Thank you! Questions?",
], size=21)

out = Path(__file__).resolve().parent / "FreshPrice_Slides.pptx"
prs.save(out)
print("saved", out, "with", len(prs.slides), "slides")
