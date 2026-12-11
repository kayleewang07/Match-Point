"""Export tidy CSVs for a Tableau Public dashboard (tableau/data/, git-ignored).

    python -m matchpoint.export_tableau                 # names removed (safe to publish)
    python -m matchpoint.export_tableau --include-names # adds player names, for private use

Tableau Public makes a workbook's data downloadable by anyone, and the source data's
terms (see README) don't allow redistributing the full dataset. So by default the
match-level file has no player names or IDs; the other files are aggregates.

Files:
  matches.csv               one row per validation/holdout match, with Elo and model
                            probabilities, the result, and (holdout) whether each list picked it
  slates.csv                one row per eligible holdout tournament day: upsets caught by
                            Elo, the model, random picks and a perfect oracle
  upset_rates_by_gap.csv    upset rate vs Elo-expected rate by season, discipline, gap band
  calibration.csv           predicted vs observed upset rate in probability bins (holdout)

Every number is recomputed from the database plus the committed predictions in
results/, and the slate totals are checked against results/holdout_slates.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .evaluate import eligible_slates, slate_picks, slate_table
from .modeling import load_rows

OUT_DIR = config.ROOT / "tableau" / "data"
SLATE_COLS = ["tournament_id", "match_date"]
GAP_EDGES = [0, 25, 50, 100, 150, 200, 300, 400, np.inf]
GAP_LABELS = ["0-25", "25-50", "50-100", "100-150", "150-200", "200-300", "300-400", "400+"]
PROB_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
MODEL_COLS = {"Elo": "p_elo", "Model (GBT)": "p_model", "Logistic regression": "p_logreg"}


def gap_band(gap: pd.Series) -> pd.Series:
    """Label each Elo gap with its band; bands sort correctly as text via a numeric prefix."""
    band = pd.cut(gap.abs(), GAP_EDGES, labels=GAP_LABELS, right=False)
    order = band.cat.codes + 1
    return order.astype(str).str.zfill(2) + " " + band.astype(str)


def attach_predictions(rows: pd.DataFrame, preds: pd.DataFrame, challenger: str) -> pd.DataFrame:
    """Join committed probabilities onto match rows; every prediction must find its match."""
    keep = preds[["match_id", "p_elo", f"p_{challenger}", "p_logreg"]].rename(
        columns={"p_elo": "p_elo_pred", f"p_{challenger}": "p_model"})
    out = rows.merge(keep, on="match_id", how="inner", validate="one_to_one")
    if len(out) != len(preds):
        raise ValueError(f"{len(preds) - len(out)} predictions have no matching row in model_rows")
    if not np.allclose(out["p_elo_pred"], out["elo_prob_dog"], atol=1e-9):
        raise ValueError("Elo probabilities in results/ disagree with model_rows; rerun the pipeline")
    return out.drop(columns="p_elo_pred").rename(columns={"elo_prob_dog": "p_elo"})


def build_matches(scored: pd.DataFrame, include_names: bool) -> pd.DataFrame:
    """Match-level table. Pick flags are set only for holdout matches on eligible slates."""
    df = scored.copy()
    df["upset"] = df["dog_won"].astype(int)
    df["gap_band"] = gap_band(df["elo_gap"])
    df["elo_pick"] = False
    df["model_pick"] = False
    df["on_eligible_slate"] = False
    hold = eligible_slates(df[df["split"] == "holdout"], SLATE_COLS)
    df.loc[hold.index, "on_eligible_slate"] = True
    df.loc[df["match_id"].isin(slate_picks(hold, "p_elo", SLATE_COLS)["match_id"]), "elo_pick"] = True
    df.loc[df["match_id"].isin(slate_picks(hold, "p_model", SLATE_COLS)["match_id"]), "model_pick"] = True
    cols = ["match_id", "split", "season", "match_date", "tournament", "tier", "tier_level",
            "round_stage", "discipline", "elo_gap", "gap_band", "p_elo", "p_model", "p_logreg",
            "upset", "on_eligible_slate", "elo_pick", "model_pick"]
    if include_names:
        cols[cols.index("discipline") + 1:cols.index("discipline") + 1] = ["dog_name", "fav_name"]
    out = df[cols].copy()
    out["tier_level"] = out["tier_level"].astype("Int64")
    out["match_date"] = pd.to_datetime(out["match_date"]).dt.date
    for c in ["elo_gap", "p_elo", "p_model", "p_logreg"]:
        out[c] = out[c].round(4)
    return out.sort_values(["match_date", "match_id"]).reset_index(drop=True)


def build_slates(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per eligible holdout slate, numbered in date order."""
    hold = eligible_slates(scored[scored["split"] == "holdout"], SLATE_COLS)
    tab = slate_table(hold, {"elo": "p_elo", "model": "p_model"}, SLATE_COLS)
    names = hold.groupby("tournament_id")[["tournament", "tier"]].first().reset_index()
    tab = tab.merge(names, on="tournament_id", how="left").sort_values(SLATE_COLS)
    tab.insert(0, "slate_number", range(1, len(tab) + 1))
    tab["match_date"] = pd.to_datetime(tab["match_date"]).dt.date
    tab["model_minus_elo"] = tab["hits_model"] - tab["hits_elo"]
    return tab.reset_index(drop=True)


def build_upset_rates(rows: pd.DataFrame) -> pd.DataFrame:
    """Observed vs Elo-expected upset rate by season, discipline and gap band (no burn-in)."""
    df = rows[rows["split"] != "burn_in"].assign(gap_band=lambda d: gap_band(d["elo_gap"]))
    out = (df.groupby(["season", "discipline", "gap_band"], observed=True)
             .agg(matches=("match_id", "size"), upsets=("dog_won", "sum"),
                  elo_expected_rate=("elo_prob_dog", "mean"))
             .reset_index())
    out["upsets"] = out["upsets"].astype(int)
    out["upset_rate"] = (out["upsets"] / out["matches"]).round(4)
    out["elo_expected_rate"] = out["elo_expected_rate"].round(4)
    return out


def build_calibration(scored: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs observed upset rate per probability bin, for each model, on the holdout."""
    hold = scored[scored["split"] == "holdout"]
    parts = []
    for name, col in MODEL_COLS.items():
        b = pd.cut(hold[col], PROB_EDGES, right=False, include_lowest=True)
        g = hold.groupby(b, observed=True).agg(matches=("match_id", "size"),
                                               mean_predicted=(col, "mean"),
                                               observed_rate=("dog_won", "mean")).reset_index()
        g["model"] = name
        g["bin"] = g[col].astype(str)
        parts.append(g.drop(columns=col))
    out = pd.concat(parts, ignore_index=True)[["model", "bin", "matches", "mean_predicted", "observed_rate"]]
    return out.round({"mean_predicted": 4, "observed_rate": 4})


def check_against_results(slates: pd.DataFrame, results_dir: Path = config.RESULTS_DIR) -> None:
    """Fail loudly if the export disagrees with the committed evaluation output."""
    ref = pd.read_csv(results_dir / "holdout_slates.csv")
    if len(ref) != len(slates):
        raise ValueError(f"export has {len(slates)} slates, results/ has {len(ref)}")
    for mine, theirs in [("hits_elo", "hits_elo"), ("hits_model", "hits_challenger")]:
        if not np.isclose(slates[mine].sum(), ref[theirs].sum()):
            raise ValueError(f"{mine} total {slates[mine].sum()} != results/ {ref[theirs].sum()}")


def main(include_names: bool = False, out_dir: Path = OUT_DIR, url: str | None = None) -> dict:
    metrics = json.loads((config.RESULTS_DIR / "metrics.json").read_text())
    challenger = metrics["challenger"]
    rows = load_rows(url)
    scored_parts = []
    for split, fname in [("valid", "valid_predictions.csv"), ("holdout", "holdout_predictions.csv")]:
        preds = pd.read_csv(config.RESULTS_DIR / fname)
        scored_parts.append(attach_predictions(rows[rows["split"] == split], preds, challenger))
    scored = pd.concat(scored_parts, ignore_index=True)

    slates = build_slates(scored)
    check_against_results(slates)
    tables = {
        "matches.csv": build_matches(scored, include_names),
        "slates.csv": slates,
        "upset_rates_by_gap.csv": build_upset_rates(rows),
        "calibration.csv": build_calibration(scored),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False)
    summary = {name: len(t) for name, t in tables.items()}
    summary["mean_upsets_per_5"] = {
        "elo": round(float(slates["hits_elo"].mean()), 3),
        "model": round(float(slates["hits_model"].mean()), 3),
        "random": round(float(slates["random_expected"].mean()), 3),
    }
    print(json.dumps(summary, indent=2))
    print(f"Wrote {len(tables)} files to {out_dir}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--include-names", action="store_true",
                    help="add player names to matches.csv (do not publish to Tableau Public)")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    main(include_names=a.include_names, out_dir=a.out)
