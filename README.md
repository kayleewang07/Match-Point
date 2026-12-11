# Match Point: BWF Upset Prediction & Scouting

**[▶ Play the live demo](https://kayleewang07.github.io/bwf-match-point/)**: pick five matches from a real 2025 tournament day, then see how you did against Elo and the model.

[![Pick Five results screen](docs/assets/results-screenshot.png)](https://kayleewang07.github.io/bwf-match-point/)

**Main finding.** On the held-out 2025 season (164 tournament days, 41 tournaments, 2,984 singles matches),
a gradient-boosted model's five daily picks caught **2.13** upsets on average vs **2.09** for Elo. The
difference is **+0.05 upsets per five picks, 95% CI −0.07 to +0.17**. The model is slightly ahead, but the
interval includes zero, so **the scouting edge over Elo is inconclusive**. Both beat random picks (1.47) by
a wide margin. The model is also better calibrated on probabilities (log loss 0.5559 vs 0.5586). *All
scouting impact here is a retrospective simulation on matches that were actually played.*

---

## Research question
> Before a tournament day starts, which five singles matches should a scout prioritize to see the most upsets?

I predict the probability that the **pre-match Elo underdog** wins, then test whether ranking matches by
that probability catches more real upsets than ranking by Elo alone, with the same budget of exactly five
picks per day.

## Results (2025 holdout)

![Five-pick headline](reports/figures/five_pick_headline.png)

| Five-pick scouting simulation | Elo | GBT challenger |
|---|---:|---:|
| Mean actual upsets caught per 5 picks | 2.085 (95% CI 1.96–2.21) | 2.134 (95% CI 1.98–2.29) |
| Total upsets caught (164 × 5 = 820 picks) | 342 | 350 |
| Days won / tied / lost vs the other | 34 / 94 / 36 | 36 / 94 / 34 |
| **Difference (GBT − Elo)** | | **+0.049, 95% CI [−0.073, +0.170]** |

Reference points: random picks 1.47 expected; a perfect oracle 3.80 (some days have fewer than 5 upsets).
The two lists share 73% of their picks. In 76% of bootstrap resamples the challenger came out ahead, which is
not enough to claim a real edge.

| Probability quality (3,230 holdout matches, upset rate 29.3%) | Log loss | Brier |
|---|---:|---:|
| Elo only | 0.5586 | 0.1901 |
| **GBT challenger** (chosen on validation) | 0.5559 | 0.1885 |
| Regularized logistic regression (not chosen) | 0.5501 | 0.1868 |

Logistic regression scored better on the holdout than the GBT. It is **reported, not swapped in**: the
challenger was fixed on 2023–24 validation log loss (GBT 0.5554 vs logistic 0.5578 vs Elo 0.5651) before the
holdout was opened.

![Calibration](reports/figures/calibration_holdout.png)

**By discipline** (scored on day slates within each discipline, same rules):

| | Matches | Upset rate | Log loss Elo → GBT | Eligible days | Elo per 5 | GBT per 5 | Diff (95% CI) |
|---|---:|---:|---|---:|---:|---:|---|
| Men's singles | 1,756 | 32.6% | 0.6047 → 0.6014 | 117 | 2.08 | 2.18 | +0.10 (−0.03, +0.23) |
| Women's singles | 1,474 | 25.4% | 0.5037 → 0.5016 | 104 | 1.75 | 1.77 | +0.02 (−0.08, +0.12) |

**Ablation: does recent form add value beyond the rating gap?** Same GBT settings, nested feature sets:

| Features | Valid log loss | Holdout log loss | Holdout upsets / 5 | Diff vs Elo (95% CI) |
|---|---:|---:|---:|---|
| Elo features only (gap, ratings, tie flag) | 0.5654 | 0.5585 | 2.134 | +0.05 (−0.01, +0.11) |
| + experience (match counts, provisional flags) | 0.5704 | 0.5615 | 2.146 | +0.06 (−0.04, +0.15) |
| + recent form (last-10, 365-day, point share, rest, in-tournament) | 0.5564 | 0.5561 | 2.134 | +0.05 (−0.07, +0.17) |
| Full model (+ head-to-head, home, stage, tier, discipline) | 0.5554 | 0.5559 | 2.134 | +0.05 (−0.07, +0.17) |

How I read it: **recent form improves the probabilities** (log loss drops from 0.5704 to 0.5564 on
validation and from 0.5615 to 0.5561 on the holdout). It **does not change which five matches get picked**
enough to catch more upsets. A GBT that sees only Elo features already gets the same 2.13. Its small edge
over raw Elo comes from re-shaping the rating gap (for example, Elo is slightly overconfident in favorites).

Other numbers: on the 2023–24 validation days the challenger's edge was +0.10 upsets per 5 (95% CI +0.01 to
+0.19). It shrank on the holdout, which is a useful reminder about selection noise.

All numbers come from [`results/metrics.json`](results/metrics.json) (machine-readable).

## Exploratory findings ([notebook](notebooks/eda.ipynb), 2007–2024 only)
* Upset rates fall steadily with the Elo gap, from about 50% at 0–25 points to about 6% at 400+. Observed rates
  run 1–2 points above Elo's expectation. ![Upsets by Elo gap](reports/figures/upset_by_elo_gap.png)
* **Counterintuitive:** within the same gap band, underdogs with *worse* recent records upset more often.
  In the 50–100 band it is 45% (n=1,374) vs 31% (n=458). A plausible reading is that raw win rates ignore
  opponent strength, so a bad run against strong players has already pulled Elo down too far.
  ![Upsets by form](reports/figures/upset_by_form.png)
* Qualifying rounds have the most upsets (36.5%), consistent with debutants whose ratings are still uncertain.
* These patterns are descriptive associations, not causal effects.

## Data source and coverage
* **Source:** [SahilMotyar/bwf-match-data](https://github.com/SahilMotyar/bwf-match-data) pinned at
  `0a68991` (2026-07-14), compiled from results that BWF publishes. **Terms:** the source states that results
  are the property of the Badminton World Federation and that it is a research/hobby redistribution with no
  BWF affiliation. It has no formal license file. So this repo **does not commit raw data**
  (`data/raw/` is git-ignored; `make data` downloads the pinned revision and verifies SHA-256 checksums). The
  public demo includes only the fields needed to replay 42 match days (344 matches) from 2025, with attribution.
* **Coverage after cleaning:** 49,530 singles matches (MS 28,216 · WS 21,314), 4,850 players, 577 tournament
  editions, 2007-01-16 → 2026-07-05, elite tiers only (Superseries / Grand Prix 2007–17; World Tour
  Super 100–1000 and Finals 2018+; World Championships and Olympics).
* Full audit, cleaning decisions and identity rules: [`reports/DATA_AUDIT.md`](reports/DATA_AUDIT.md).

## Evaluation design
| Piece | Choice |
|---|---|
| **Prediction cutoff** | The source has real match dates but no order within a day. All Elo ratings and SQL features are **frozen at the start of each match day**; that day's results update ratings only after every match that day has been predicted. Only results from earlier days are used. |
| **Elo baseline** | Chronological, separate MS and WS pools, start 1500, K = 56 (×2.5 for players with < 15 prior matches). K was tuned on 2008–22 one-step-ahead log loss only. |
| **Underdog / target** | Lower pre-match Elo = underdog. Target = underdog wins. **Ties** (1,293, mostly two debutants at 1500): the player with fewer prior matches is the underdog, then the later `player_id`. The rule never looks at results and the same rows are used for every model. |
| **Splits** | 2007 burn-in (Elo warm-up only) · train 2008–2022 (37,419) · validation 2023–2024 (6,380) · **holdout 2025** (3,230, latest complete season) · 2026 partial, excluded. |
| **Models** | Elo probability; L2 logistic regression (median impute + missing indicators + scaling); histogram gradient-boosted trees. Tuned on validation log loss, refit on train+valid with the frozen settings, scored once on the holdout. No calibration step was applied. |
| **Scouting simulation** | Slate = one tournament day, MS + WS together (what a scout on site sees). Eligible if ≥ 6 matches: 164 of 246 holdout days, covering 92% of holdout matches. Each method takes its top 5; ties broken by a result-blind hash. |
| **Uncertainty** | Paired bootstrap, 10,000 reps, **resampling whole tournaments** (all their days together), since days within a tournament share players and conditions. |

Features (all computed in SQL with window functions or in chronological Python, strictly before the match day):

| Feature group | Examples | Availability |
|---|---|---|
| Rating | Elo gap, both ratings, Elo-implied probability, tie flag | all matches |
| Experience | log prior matches, provisional (< 15 matches) | all matches |
| Recent form | last-10 win rate, last-10 point share − 0.5, 365-day win rate and volume | missing for debutants (6%) |
| Rest / schedule | days since last match (capped at 365), matches earlier in this tournament, came through qualifying | all; rest missing for debutants |
| Head-to-head | prior meetings, underdog's share of prior H2H wins | rate missing when no prior meeting (68%) |
| Context | round stage, qualifying flag, tier level 1–5, home flags, discipline | stage missing for 96 blank rounds |

Full definitions: `FEATURE_DOC` in [`src/matchpoint/features.py`](src/matchpoint/features.py) and the SQL in
[`sql/03_features.sql`](sql/03_features.sql). Current-match scores, duration, winner, later rankings and
anything from later matches are excluded, and tests enforce this.

## Setup and reproduction
Requirements: Python 3.11+, Docker (or any PostgreSQL 14+ via `MATCHPOINT_DATABASE_URL`), `make`, `curl`.

```bash
make setup
```

```bash
make db
```

```bash
make data
```

```bash
make pipeline
```

```bash
make test
```

`make pipeline` runs ingest → SQL features + Elo → training → evaluation → demo export → EDA (about 3 minutes
on a laptop). Each step can be run alone: `make ingest`, `make features`, `make train`, `make evaluate`,
`make export`, `make eda`. Ingestion is one transaction that rebuilds the tables and rolls back if any
integrity check fails, so it is safe to rerun.

Demos:

```bash
make app
```

```bash
make demo
```

`make app` launches the Streamlit "Pick Five" app. `make demo` serves the static GitHub Pages site at
http://localhost:8765.

### Tests (`tests/`, 32 tests on synthetic fixtures with no real BWF data)
* **Leakage:** changing every result after a cutoff leaves all earlier features and Elo unchanged; flipping a
  result on day D leaves every feature for day D unchanged (and changes later days, so the test has power).
* **Pipeline:** integrity checks pass, reruns are identical, a load that breaks a foreign key rolls back.
* **Parsing:** duplicate removal, edition splitting, `QF` ≠ qualifying, retirement scoring, whitespace identity.
* **Evaluation:** exactly five picks from the same slate, deterministic tie-breaks, bootstrap sanity.
* **Demo:** the exported JSON matches `metrics.json` and the per-day evaluation table, pre-reveal fields
  contain no outcomes, the static site uses only relative paths, and the Streamlit pick/reveal/reset flow works.
* **Tableau export:** each list picks exactly five per eligible slate, predictions must join one-to-one with
  their matches, player names are left out unless asked for, and slate totals must match `results/`.

### Tableau Public dashboard
`make tableau` writes four tidy CSVs (matches, slates, upset rates by Elo gap, calibration) to `tableau/data/`,
after checking they reproduce the per-day results in `results/`. [`tableau/README.md`](tableau/README.md) walks
through building and publishing the dashboard. The default export has no player names, so it is safe to publish.

## Repository layout
```
sql/               01_schema.sql, 02_checks.sql, 03_features.sql   (readable, version-controlled SQL)
src/matchpoint/    parse, ingest, elo, features, modeling, evaluate, export_demo, export_tableau
notebooks/         eda.ipynb (executed) + build_eda.py
app/               streamlit_app.py ("Pick Five")
docs/              static GitHub Pages demo (index.html, app.js, styles.css, data/pick_five_demo.json)
results/           metrics.json, model_selection.json, pick_five_demo.json, predictions, per-day table
reports/           figures/, DATA_AUDIT.md, interview_walkthrough.md
tableau/           Tableau Public build guide (data/ is generated and git-ignored)
tests/             fixtures/ (synthetic) + focused tests
```

### Demo export (`results/pick_five_demo.json`)
Documented in its `schema` field. `headline` holds the holdout numbers plus pre-formatted `display` strings, so
every surface shows identical figures. Each item in `slates` is one 2025 match day (all holdout days with 8–12
matches; chosen without looking at outcomes). Inside a slate, each match's `pre` block has only information
known at the start of the day; `post` holds the result; `elo_pick` / `model_pick` mark the five picks of each
list. The `explain` block describes one model pick using recorded pre-match features. That pick is chosen by
how much the model disagrees with Elo, not by its result.

## Limitations
* **Retrospective, not live.** Slates are the matches actually played. Main draws are published before a
  tournament, but later-round pairings depend on earlier results, and I could not verify when each day's order
  of play was announced.
* **The headline is inconclusive.** 164 days in 41 tournaments is a small sample for a 5-pick metric. The
  interval is about ±0.12 upsets per day.
* **Identity from names.** There are no official player IDs in the source (see the audit for residual risk).
* **Elite tiers only.** Players' results at lower-grade events are invisible, so Elo for players coming up
  from lower tiers lags.
* The GBT grid's best settings sit at its simplest edge (4 leaves) and logistic regression's best C (0.003)
  sits at its strongest-regularization edge. Both point to modest signal beyond Elo.
* 904 retirements and partial results are kept as recorded. A retirement "upset" is not something a scout
  could foresee.

## Publishing
The demo is served by GitHub Pages from `main` → `/docs`. To publish your own fork the same way:

```bash
gh repo create bwf-match-point --public --source=. --remote=origin --push
```

Then on GitHub go to **Settings → Pages → Build and deployment**, set *Source: Deploy from a branch*,
*Branch: `main`*, folder **`/docs`**, and click **Save**. After a minute or two the demo is live at
`https://<your-username>.github.io/bwf-match-point/`.

Without the `gh` CLI: create an empty public repo named `bwf-match-point` on github.com (no README or license),
then:

```bash
git remote add origin https://github.com/<your-username>/bwf-match-point.git
```

```bash
git push -u origin main
```

Résumé bullet and interview walkthrough: [`reports/interview_walkthrough.md`](reports/interview_walkthrough.md).

## License
Code: [MIT](LICENSE). Match data is **not** covered by this license: results belong to the Badminton World
Federation and are used via [SahilMotyar/bwf-match-data](https://github.com/SahilMotyar/bwf-match-data);
see [Data source and coverage](#data-source-and-coverage).
