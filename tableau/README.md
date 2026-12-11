# Tableau Public dashboard

A step-by-step build for a one-page "Match Point" dashboard in **Tableau Public**
(free). It uses four CSVs exported from the pipeline. Build time: about 45 minutes the
first time.

## 1. Export the data

```bash
make tableau          # or: python -m matchpoint.export_tableau
```

This needs the database from `make all` (it reads `model_rows`) plus the committed
predictions in `results/`. It writes `tableau/data/` and checks that the slate totals
match `results/holdout_slates.csv` before writing anything.

| File | Rows | Grain |
|---|---:|---|
| `matches.csv` | 9,610 | one validation (2023–24) or holdout (2025) match |
| `slates.csv` | 164 | one eligible 2025 tournament day |
| `upset_rates_by_gap.csv` | ~300 | season × discipline × Elo-gap band, 2008–2025 |
| `calibration.csv` | 20 | model × predicted-probability bin, 2025 |

**Publishing note.** Anyone can download the data behind a Tableau Public workbook. The
source data can't be redistributed in full, so the default export has **no player
names or IDs**, and three of the four files are aggregates. `--include-names` adds
names for a private copy only; don't publish that version.

## 2. Get Tableau Public

1. Create a free account at <https://public.tableau.com/>.
2. Download **Tableau Public** (desktop app) from the same site and sign in.
3. *Connect → Text file* → `slates.csv`. Then *Data → New Data Source* for each of the
   other three files. Keep them as **separate data sources** (they have different grains).

## 3. Build the sheets

### Sheet 1: "Upsets caught per five picks" (slates.csv)

1. Create calculated fields:
   - `Elo` = `AVG([Hits Elo])`
   - `Model` = `AVG([Hits Model])`
   - `Random` = `AVG([Random Expected])`
   - `Perfect` = `AVG([Oracle])`
2. Drag **Measure Values** to Columns, **Measure Names** to Rows; keep only the four
   fields above. Sort descending.
3. Labels on, format to 2 decimals. Color: Model `#2a78d6`, Elo `#eb6834`, others grey.
4. Expected values: Model 2.13, Elo 2.09, Random 1.47, Perfect 3.80.
5. Title: *Both beat random picks; the model's edge over Elo is inconclusive*.

### Sheet 2: "Upsets caught over the 2025 season" (slates.csv)

1. `Slate Number` (dimension, continuous) → Columns.
2. `SUM([Hits Model])` and `SUM([Hits Elo])` → Rows, then right-click each →
   *Quick Table Calculation → Running Total*. Use *Dual Axis* and *Synchronize Axis*.
3. Optional third line: running total of `Random Expected`.
4. Tooltip: `Tournament`, `Match Date`, `N Upsets`, `Model Minus Elo`.
5. The lines should end at 350 (model) and 342 (Elo).

### Sheet 3: "Bigger Elo gaps mean fewer upsets" (upset_rates_by_gap.csv)

1. Calculated fields:
   - `Observed upset rate` = `SUM([Upsets]) / SUM([Matches])`
   - `Elo expected rate` = `SUM([Elo Expected Rate] * [Matches]) / SUM([Matches])`
2. `Gap Band` → Columns (it sorts correctly because of the `01`–`08` prefix; hide the
   prefix with an alias if you like).
3. Both rate fields → Rows, Dual Axis, Synchronize. Bars for observed, a line for expected.
4. Filters: `Season` (range slider, default 2008–2024) and `Discipline`; *Show Filter*.
5. Takeaway to put in the caption: upset rates fall from about 50% in the 0–25 band
   to about 6% at 400+, and run slightly above what Elo expects.

### Sheet 4: "Is a 30% prediction really 30%?" (calibration.csv)

1. `Mean Predicted` → Columns, `Observed Rate` → Rows, both as **AVG** and dimension
   `Model` + `Bin` on Detail. Fix both axes to 0–0.7.
2. `Model` → Color, `Matches` → Size. Mark type: Circle.
3. Diagonal reference: duplicate `Mean Predicted` onto Rows, make it Dual Axis,
   Synchronize, mark type Line, color light grey. Points on the line are well calibrated.

### Sheet 5: "The model's 2025 picks" (matches.csv)

1. Filters: `Split` = holdout, `Model Pick` = True.
2. Rows: `Match Date`, `Tournament`, `Round Stage`, `Discipline`.
   Text: `P Model`, `P Elo`, `Elo Gap`. Color: `Upset` (green = 1).
3. Add `Elo Pick` to Rows to show where both lists agreed (73% of picks).

## 4. Assemble the dashboard

1. *New Dashboard*, size **Automatic** (or 1200 × 1400 for a long scroll).
2. Layout, top to bottom:
   - Title text: *Which five matches should a scout watch? Elo vs a gradient-boosted
     model on the 2025 BWF season*.
   - Sheet 1 (left) and Sheet 2 (right).
   - Sheet 3 (left) and Sheet 4 (right).
   - Sheet 5, full width.
   - Footer text: data source and terms (copy from the main README), link to this repo
     and the live demo.
3. Use Sheet 2 as a filter (*Use as Filter*), so clicking a day filters Sheet 5. Sheet 5
   needs a matching `Match Date` field for this to work.

## 5. Publish

*File → Save to Tableau Public*. Then add the link to the main README and your resume.
Re-export and republish whenever the pipeline changes.
