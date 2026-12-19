# Report, Pitch Slides, and Submission PDF Corrections

This file documents every discrepancy found between the compiled binary deliverables (`docs/pdf/Moodle_Submission_freshprice.pdf`, `docs/pdf/Final_Report.docx`, and `docs/pdf/Slides.pdf`) and the verified implementation/evaluation (`scripts/evaluate.py`, `freshprice/env.py`, `results/eval_results.json`), together with exact page references and replacement text.

The editable Markdown sources (`docs/00_moodle_cover.md`, `docs/02_mdp_specification.md`, `docs/03_final_report.md`, `docs/04_feasibility_memo.md`) have already been updated to match these verified values. Binary `.pdf` and `.docx` files were not regenerated here (`pypandoc`/`python-docx` are not installed in the `freshprice` Python 3.10 runtime environment) and must be re-exported before final Moodle upload.

---

## 1. Corrections for `docs/pdf/Moodle_Submission_freshprice.pdf` (Pages 1–22)

### Cover Page (Page 1)
- **Runtime claim:** *"CPU only, no training, about 40 seconds."*
  - **Replace with:** *"Evaluates both PPO and DQN agents plus 4 non-RL baselines on 600 held-out test batches, runs reward ablation, robustness tests, failure analysis, and an example trace. CPU only, no training, about 1–2 minutes (68–82 seconds measured locally on Windows CPU)."*

### Final Report — Abstract & Section 1 (Page 2)
- **MDP / POMDP terminology (Abstract):** *"We model hourly markdown pricing of one perishable batch as a Markov decision process..."*
  - **Replace with:** *"We formulate hourly markdown pricing of one perishable batch as a Markov decision process (MDP) at the simulator level, which is partially observable (a POMDP) from the agent's perspective because daily demand intensity is unobserved."*
- **Missing DQN comparison (Abstract):** Add: *"In a 3-seed comparison under the same environment, full-profit reward, `128×128` hidden MLP width, and 500k-step budget, DQN achieves **200.7 ± 1.8 EGP/batch** and **0.80%** mean per-batch waste (**1.09%** unit-weighted waste), but changes prices nearly twice as often (11.4 vs. 6.2 changes/batch), so PPO remains deployed."*
- **3-seed PPO mean & waste precision (Abstract):** Replace `218 ± 5 EGP` / `1.0%` with `218.1 ± 5.0 EGP/batch` and `1.00% ± 0.27%` mean per-batch waste (`1.33%` mean unit-weighted waste; deployed PPO seed 0: `222.4 EGP`, `1.15%` batch waste, `1.53%` unit-weighted waste, `466 / 30,504` units).
- **Demand collapse wording (Abstract):** Replace *"a sudden demand collapse"* with *"sustained low demand (`0.5×` shoppers from episode start)"*.
- **Runtime (Abstract):** Replace *"in about 40 seconds"* with *"CPU-only without training (68–82 s measured locally on Windows CPU)"*.

### Final Report — Section 3 & Section 5 (Pages 3–4)
- **Section 3 (Page 3):** Explicitly state that with hidden daily demand $M$, the complete simulator state is an MDP while the agent's 14-dimensional observation vector $o_t$ defines a partially observable decision problem (POMDP).
- **Section 5 (Page 4):** Add the DQN comparison training configuration (exact `scripts/train.py` settings: Q-network + target network, `128×128` MLP hidden width, 500k steps, 3 seeds, `lr=1e-4`, replay buffer `200,000`, `learning_starts=10,000`, `batch_size=256`, `gamma=0.995`, `train_freq=4`, `target_update_interval=5,000`, $\epsilon$ decay `1.0 -> 0.02` over first 20% of steps). Note that `training_curves.png` in `results/figures/` already includes the DQN validation curve.

### Final Report — Section 6 (Pages 4–7)
- **Evaluation fairness (Page 4, Section 6 intro):** Replace *"with identical batches for every policy"* and *"Every policy faces the same batches"* (Page 5) with: *"Policies are evaluated using matched initial conditions and random seeds (`env.reset(seed=seed+i)` sets the same initial inventory, starting weekday, and hidden demand multiplier $M$; because `env.step()` draws policy-dependent `Binomial(arrivals, p_buy)` realizations from the shared RNG stream, subsequent hourly draws can diverge after `t = 0`)."*
- **Waste metric definitions & Table 6.1 (Pages 4–5):**
  - Clarify that the `Waste` column (`1.15%` / `1.2%` for deployed PPO seed 0, `1.00%` 3-seed mean, `3.67%` pacing, `13.76%` sticker) is the **arithmetic mean of per-batch waste percentages**, whereas `466 / 30,504 = 1.53%` (deployed PPO), `1,228 / 30,504 = 4.03%` (pacing), and `5,447 / 30,504 = 17.86%` (sticker) are **unit-weighted total waste rates**.
  - Update `RL PPO seed 2` profit from `219.4` to `219.3` (`219.335`), and `RL mean ± std` from `218.2 ± 5.0` to `218.1 ± 5.0` (`218.14 ± 4.95`).
  - Clarify *"91% fewer units"* as *"91.4% fewer expired units vs. sticker schedule (466 vs. 5,447; −16.33 pp unit-weighted) and 62.1% fewer expired units vs. pacing rule (466 vs. 1,228; −2.50 pp unit-weighted)."*
- **Section 6.3 (Page 5):** Update Full-profit 3-seed mean from `218.2` to `218.1`.
- **Missing Section 6.3b / 6.4 (Page 5):** Insert the **Algorithm comparison: PPO vs. DQN** subsection and table (`DQN 3-seed mean: 200.7 ± 1.8 EGP`, `0.80% ± 0.13%` mean batch waste, `1.09%` unit-weighted waste, `11.4` avg price changes vs. PPO `218.1 ± 5.0 EGP`, `1.00%` batch waste, `6.2` avg price changes; explain operational cost of frequent price changes and why PPO stays deployed).
- **Section 6.5 (Page 7):** Change *"Demand collapse (×0.5 shoppers)"* to *"Sustained low demand (`0.5×` shoppers from `t=0`)"* and explain that `demand_multiplier = 0.5` is fixed from episode start (not a sudden mid-episode shift). Preserve the finding that PPO earns higher profit (`−513.6` vs. `−740.5 EGP`) but incurs higher waste (`9.1%` vs. `5.4%`).
- **Section 6.6 (Page 7):** Clarify *"waste rises from 1.2% to 3.2%"* as mean per-batch waste (`1.15%` overall to `3.2%` when `M < 0.75`).

### Final Report — Sections 7, 8, 9 (Pages 7–8)
- **Section 7 Business case (Page 7):** Explicitly state all assumptions for `≈ 7.5 M EGP/year`: **40 batches/day × 365 days/year × +513.7 EGP/batch** (deployed PPO seed 0 vs. sticker schedule) = `≈ 7.50 M EGP/year` and `≈ 121,204` fewer expired units/year (`(5,447 - 466) / 600 × 40 × 365`); vs. pacing rule (`+257.3 EGP/batch`), the scenario is `≈ 3.76 M EGP/year` and `≈ 18,542` fewer expired units/year. Label clearly as an illustrative simulation-based scenario requiring real POS data and an 8-week pilot.
- **Section 7 Prototype command (Page 7):** Replace `docker run -p 8501:8501 <image> demo` with `docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo` (open `http://localhost:8501`).
- **Section 8 Reproducibility (Page 8):** Replace `about 40 seconds` with `68–82 seconds measured locally on Windows CPU`; replace `0.17 ms` with `0.228–0.261 ms per decision` (`38,025` parameters); replace `docker run ... test` with `docker run --rm reem21/dsai402-2627-freshprice:final test`.
- **Section 9 Conclusion (Page 8):** Add the DQN comparison summary (`200.7 ± 1.8 EGP`, `0.80%` mean batch waste, `11.4` price changes) and replace *"demand collapses"* with *"sustained low demand (`0.5×`)"*.

---

## 2. Corrections for `docs/pdf/Final_Report.docx`

`Final_Report.docx` already includes Section 6.3b (DQN comparison), so only the targeted text/numerical refinements from `docs/03_final_report.md` apply:
1. Update `218.2` → `218.1` and `RL PPO seed 2` `219.4` → `219.3` (Abstract, Sections 6.1, 6.3, 6.3b).
2. Add the **MDP vs. POMDP** clarification (Abstract & Section 3).
3. Add explicit **mean batch waste vs. unit-weighted waste (`total_expired / total_units`)** definitions and percentages (Section 6.1, 6.2, 6.3b).
4. Replace *"identical batches for every policy"* / *"Every policy faces the same batches"* with *"matched initial conditions and random seeds"* and note RNG coupling in `env.step()` (Section 6).
5. Clarify shared `128×128` hidden MLP width vs. algorithm-specific actor-critic (PPO) / Q-network + target network (DQN) setup (Section 5).
6. Replace *"sudden demand collapse"* / *"demand collapse"* with *"sustained low demand (`0.5×` shoppers from `t=0`)"* (Abstract, Section 6.5, Section 9).
7. Replace `<image>` and `docker run ... test` with full `reem21/dsai402-2627-freshprice:final` commands and `http://localhost:8501` (Section 7 & 8).
8. Replace `40 seconds` / `0.17 ms` with measured local Windows CPU runtime `68–82 s` and `0.228–0.261 ms` (Abstract & Section 8).
9. Explicitly state assumptions for `≈ 7.50 M EGP/year` (vs. stickers) and `≈ 3.76 M EGP/year` (vs. pacing) in Section 7.

---

## 3. Corrections for `docs/pdf/Slides.pdf` (Pages 1–15; also in `Moodle_Submission_freshprice.pdf` Pages 10–17)

1. **Slide 5 (`MDP formulation`):** Clarify that the hidden daily demand multiplier $M$ makes the decision problem partially observable (a POMDP) from the agent's 14-dim observation perspective.
2. **Slide 7 / New Comparison Slide (`PPO vs. DQN`):** Add DQN 3-seed comparison (`200.7 ± 1.8 EGP/batch`, `0.80%` mean batch waste / `1.09%` unit-weighted waste, `11.4` avg price changes vs. PPO `218.1 ± 5.0 EGP/batch`, `1.00%` mean batch waste / `1.33%` unit-weighted waste, `6.2` avg price changes; explain why PPO remains deployed).
3. **Slide 9 (`Results on held-out test batches`):** Update `218` → `218.1 ± 5.0`, clarify `1.00%` mean batch waste (`1.15%` / `1.53%` unit-weighted for deployed PPO seed 0) vs. `13.76%` / `17.86%` unit-weighted for stickers. Add a note that policies use matched initial conditions and random seeds.
4. **Slide 11 (`Where it works, and where it fails`):** Rename *"Demand collapse (x0.5 shoppers)"* to *"Sustained low demand (x0.5 shoppers)"*, update `593 / 0%` → `594 / 0.3%` (`593.5 EGP`), and `12%` → `11.5%` (69/600 batches).
5. **Slide 12 (`Live demo: the container`):** Update *"loads the 3 trained agents"* → *"loads the trained PPO & DQN agents (9 checkpoints)"*; update `about 40 s` → `about 1–2 min (68–82 s measured locally)`; update `0.16 ms` → `0.23–0.26 ms`; add `http://localhost:8501` explicitly.
6. **Slide 13 (`Business case`):** Note that `+3.76 M EGP/year` (`18,542` units/yr) is vs. the pacing rule (`+257.3 EGP/batch × 40 × 365`), whereas vs. today's sticker schedule (`+513.7 EGP/batch × 40 × 365`) the illustrative scenario is `≈ 7.50 M EGP/year` (`121,204` units/yr), and mark both as simulation-based assumptions pending a pilot.
