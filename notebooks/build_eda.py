"""Builds notebooks/eda.ipynb (run once; then `make eda` executes it)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Match Point: exploratory data analysis

**Scope.** BWF elite-tier men's (MS) and women's (WS) singles, 2007 to July 2026, from the pinned
source revision. To keep the 2025 holdout untouched, the **pattern sections use only the burn-in,
training and validation seasons (2007–2024)**. Coverage and missingness cover every season.

Everything below is **descriptive**: group rates with 95% intervals, not causal effects. An
"upset" means the player with the lower Elo at the start of the match day wins.""")

code("""import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from matchpoint.modeling import load_rows
from matchpoint import config
FIG = config.FIGURES_DIR; FIG.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C1, C2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
rows = load_rows()
audit = json.loads((config.RESULTS_DIR / "ingest_audit.json").read_text())
print(json.dumps(audit, indent=1))""")

md("## 1. Coverage over time\nThe 2020–2021 dip is the COVID-19 suspension. 2026 is partial (to July 5), so the latest *complete* season, 2025, is the holdout.")
code("""cov = rows.groupby(["season", "discipline"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(9, 3.6))
x = np.arange(len(cov))
ax.bar(x - 0.2, cov["MS"], 0.38, color=C1, label="Men's singles")
ax.bar(x + 0.2, cov["WS"], 0.38, color=C2, label="Women's singles")
ax.set_xticks(x, cov.index, rotation=45); ax.set_ylabel("Matches"); ax.legend(frameon=False)
ax.set_title("Matches per season", loc="left"); fig.tight_layout(); fig.savefig(FIG / "coverage.png")
split = rows.groupby("split").agg(matches=("match_id", "size"), seasons=("season", lambda s: f"{s.min()}–{s.max()}"),
                                  upset_rate=("dog_won", "mean")).round(3)
display(cov.T); display(split)""")

md("## 2. Missingness and identity\nRaw source columns are complete except `round` (96 blank) and `host_location`. "
   "Missing *features* are structural: a debutant has no last-10 record, and a first meeting has no head-to-head rate. "
   "The models keep them as missing (imputed with an indicator for logistic regression; native NaN handling in the trees), never as zero.")
code("""raw = pd.concat([pd.read_csv(config.RAW_DIR / f, dtype=str, keep_default_na=False, na_values=[""])
                 for f in config.SINGLES_FILES.values()])
miss_raw = raw.isna().mean().rename("raw_missing_share")
feat = ["dog_win_rate_last10", "fav_win_rate_last10", "dog_days_since_last", "dog_win_rate_365d",
        "h2h_dog_win_rate", "round_rank"]
miss_feat = rows[feat].isna().mean().rename("feature_missing_share")
display(miss_raw.to_frame().round(4)); display(miss_feat.to_frame().round(4))
print("Elo exact ties (tie policy applied):", int(rows.elo_tie.sum()), "of", len(rows))
print("Matches with incomplete scores (retirement/partial):", int(rows.incomplete_score.astype(str).eq('True').sum()))""")

md("## 3. Upset rate by Elo gap\nObserved upset rates fall steadily with the gap, from about 50% for near-even matches to about 6% above 400 points. They sit 1–2 points above the Elo expectation in most bands, so raw Elo is slightly overconfident in favorites.")
code("""eda = rows[rows["split"].isin(["burn_in", "train", "valid"])].copy()
def rate_table(df, by):
    g = df.groupby(by, observed=True).agg(n=("dog_won", "size"), upset_rate=("dog_won", "mean"),
                                         elo_expected=("elo_prob_dog", "mean"))
    g["ci95"] = 1.96 * np.sqrt(g.upset_rate * (1 - g.upset_rate) / g.n)
    return g.round(3)
eda["gap_bin"] = pd.cut(eda["elo_gap"], [-0.1, 25, 50, 100, 150, 200, 300, 400, 2000],
                        labels=["0-25", "25-50", "50-100", "100-150", "150-200", "200-300", "300-400", "400+"])
gap = rate_table(eda, "gap_bin"); display(gap)
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(gap))
ax.errorbar(x, gap.upset_rate, yerr=gap.ci95, color=C1, marker="o", lw=2, ms=7, label="Observed upset rate")
ax.plot(x, gap.elo_expected, color=C2, marker="s", lw=2, ms=6, ls="--", label="Elo-expected")
for xi, (r, n) in enumerate(zip(gap.upset_rate, gap.n)):
    ax.annotate(f"n={n:,}", (xi, r), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color=INK2)
ax.set_xticks(x, gap.index); ax.set_xlabel("Pre-match Elo gap (favorite − underdog)"); ax.set_ylabel("Upset rate")
ax.set_ylim(0, 0.6); ax.legend(frameon=False); ax.set_title("Upset rate by Elo gap, 2007–2024", loc="left")
fig.tight_layout(); fig.savefig(FIG / "upset_by_elo_gap.png")""")

md("## 4. Recent form beyond the rating gap\nWithin each Elo-gap band, matches are split by whether the underdog's last-10 win rate beats the favorite's. "
   "If form carried no information beyond Elo, the lines would overlap. Pairs where either player has no history are excluded (group sizes shown).")
code("""f = eda.dropna(subset=["form_diff_last10"]).copy()
f["gap_band"] = pd.cut(f["elo_gap"], [-0.1, 50, 100, 200, 2000], labels=["0-50", "50-100", "100-200", "200+"])
f["form"] = pd.cut(f["form_diff_last10"], [-1.01, -0.2, 0.2, 1.01], labels=["underdog worse form", "similar", "underdog better form"])
form = rate_table(f, ["gap_band", "form"]); display(form)
fig, ax = plt.subplots(figsize=(8, 3.6))
for lab, color, mk in [("underdog worse form", C2, "s"), ("underdog better form", C1, "o")]:
    s = form.xs(lab, level="form")
    ax.errorbar(np.arange(len(s)), s.upset_rate, yerr=s.ci95, color=color, marker=mk, lw=2, ms=7, label=lab)
ax.set_xticks(range(4), ["0-50", "50-100", "100-200", "200+"]); ax.set_xlabel("Elo gap band")
ax.set_ylabel("Upset rate"); ax.legend(frameon=False); ax.set_ylim(0, 0.6)
ax.set_title("Upset rate by recent form within Elo-gap bands", loc="left"); fig.tight_layout(); fig.savefig(FIG / "upset_by_form.png")""")

md("## 5. Tournament stage and tier\nQualifying rounds involve more debutants, whose ratings are uncertain. Group sizes for the rare stages (Group, Bronze) are small.")
code("""stage_order = ["Qualification", "R64", "R32", "Group", "R16", "QF", "SF", "Bronze", "Final", "Unknown"]
eda["round_stage"] = pd.Categorical(eda["round_stage"], stage_order, ordered=True)
display(rate_table(eda, "round_stage"))
display(rate_table(eda, "tier_level"))
display(rate_table(eda, "discipline"))""")

md("""## Takeaways (descriptive)
* **Elo is a strong baseline.** Upset rates fall steadily with the pre-match gap and track the Elo expectation, running 1–2 points higher (Elo is slightly overconfident).
* **Recent form points the opposite way from intuition.** Within the same gap band, underdogs with a *worse* last-10 record than the favorite pull off upsets *more* often. In the 50–100 band it is 45% (n=1,374) vs 31% (n=458). One plausible reading: raw win rates ignore opponent strength. A poor run often comes from facing strong opponents and has already pulled Elo down too far, while a hot streak against weaker fields pushes Elo up. The models can learn this correction, and the ablation on the holdout checks whether it helps.
* **Stage.** Qualifying rounds have the highest upset rate (36.5%, n=8,277), consistent with debutants whose ratings are still uncertain. Finals and semifinals are also above average: these are the closest-matched pairings.
* **Discipline.** Women's singles upsets are slightly rarer than men's (28.0% vs 30.3%), so the models include a discipline flag.
* These are associations in observational data, not causal effects.""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/eda.ipynb")
print("wrote notebooks/eda.ipynb")
