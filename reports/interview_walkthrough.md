# Résumé bullet and interview walkthrough

## Résumé bullet (verified against `results/metrics.json`)

> **Match Point: BWF upset prediction & scouting** (Python, PostgreSQL, SQL window functions, scikit-learn, Streamlit). Built a leakage-tested pipeline over 49.5K elite badminton singles matches (2007–2026) with day-frozen Elo and pre-match form features. In a retrospective five-pick scouting simulation on the held-out 2025 season, a gradient-boosted model caught 2.13 upsets per 5 picks vs 2.09 for Elo and 1.47 for random picks. A tournament-clustered bootstrap showed the edge over Elo was inconclusive (+0.05, 95% CI −0.07 to +0.17).

Shorter variant:

> Predicted badminton upsets from 49.5K BWF matches with a PostgreSQL + Python pipeline and day-frozen Elo; a gradient-boosted model's five daily picks caught 2.13 upsets vs Elo's 2.09 on a held-out season (95% CI for the gain: −0.07 to +0.17), shipped as an interactive "Pick Five" demo.

## Two-minute walkthrough

**1. The question.** As a player, I know a scout or a fan at a tournament can only really watch a few courts.
So the question is: before the day starts, which five singles matches are most likely to be upsets? I define
an upset as the player with the lower Elo rating at the start of the day winning.

**2. The prediction cutoff.** The data has real match dates but not the order of matches within a day. If
I updated ratings match by match, a 9 a.m. result could leak into a 3 p.m. prediction on the same day. So I
freeze every rating and feature at the start of the day, predict all of that day's matches, and only then
apply the day's rating updates. Two regression tests enforce this. One flips every result after a cutoff
and checks that earlier features don't move. The other flips a result on day D and checks that every
feature on day D stays the same.

**3. The Elo baseline.** Elo is the natural, hard-to-beat baseline: it's already a probability model of who
wins. I run it chronologically with separate men's and women's pools and a larger K-factor for players with
fewer than 15 matches. I tuned K on training seasons only. It is well calibrated: upset rates fall from
about 50% at near-even ratings to about 6% at 400+ points. Exact Elo ties, mostly two debutants at 1500,
follow a fixed result-blind rule, so every model is scored on the same rows with the same labels.

**4. The challenger.** I compared regularized logistic regression and gradient-boosted trees using the Elo
gap, experience, recent form, rest, head-to-head and tournament stage. I trained on 2008–22, picked the
model and its settings on 2023–24, and opened 2025 exactly once. Gradient boosting won on validation, so
it's the challenger, even though logistic regression ended up slightly better on the holdout. I report that
rather than swapping models after the fact.

**5. The five-pick metric.** Log loss tells you whether probabilities are good. A scout cares about
something else: of my five picks today, how many were real upsets? So for every 2025 tournament day with at
least 6 matches (164 days), each method gets exactly five picks from the same matches, and I count the hits.
Elo averaged 2.09, the model 2.13, and random picks 1.47.

**6. What the confidence interval tells us.** The difference is +0.05 upsets per day, with a 95% interval of
−0.07 to +0.17. I resample whole tournaments, not individual days, because days within a tournament share
players and conditions; treating them as independent would make the interval too narrow. The interval
includes zero, so the honest conclusion is: the model is no worse than Elo, its probabilities are slightly
better (log loss 0.556 vs 0.559), but I can't claim it finds more upsets. The ablation explains why: recent
form improves probability calibration, but it doesn't change the top five picks much.

**7. What I'd do next.** More holdout seasons (or rolling-origin evaluation) to tighten the interval,
opponent-adjusted form instead of raw win rates (the EDA showed raw form points the "wrong" way), and
lower-tier results so that Elo for rising players isn't lagging.

## Likely follow-up questions
* *Why not just use world rankings?* Rankings are points-based and lag, and the source doesn't include
  historical rankings as of each date. Using current rankings would leak future information.
* *Isn't the slate itself leaky?* Partly. It's the set of matches actually played, so later rounds depend on
  earlier results. That's why I call it a retrospective simulation, and why both methods see the exact same slate.
* *Why log loss to pick the model instead of the five-pick metric?* Five picks per day is a very noisy target
  (the validation edge was +0.10 and shrank to +0.05 on the holdout). Log loss is a proper scoring rule and is
  far more stable for model selection.
