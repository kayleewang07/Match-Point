"""Export the Pick Five demo data (results/pick_five_demo.json + docs/data copy).

Slate selection is outcome-blind: every eligible 2025 holdout tournament day
with 8-12 singles matches is exported (mostly quarterfinal days), so the demo
is not cherry-picked. Only fields needed for the replay are included, with
attribution to the source; the full dataset is never redistributed.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from . import config
from .evaluate import slate_picks
from .modeling import load_rows

MIN_DEMO, MAX_DEMO = 8, 12
SCHEMA_DOC = {
    "headline": "Holdout five-pick result copied from results/metrics.json",
    "slates[].matches[].pre": "Shown BEFORE reveal: names, Elo, records - all known at the start of the match day",
    "slates[].matches[].post": "Shown only AFTER reveal: actual result and score",
    "slates[].matches[].elo_pick / model_pick": "Whether the match is in that list's five picks for this slate",
    "slates[].explain": "One model pick explained from its recorded pre-match features (chosen without looking at the result)",
}


def _rec(rate, n):
    if n is None or np.isnan(n) or n == 0 or rate is None or np.isnan(rate):
        return None
    w = int(round(rate * n))
    return {"wins": w, "losses": int(n) - w}


def _num(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def explain(row) -> dict:
    facts = []
    gap = row["elo_gap"]
    facts.append(f"Elo gap was only {gap:.0f} points" if gap < 100 else f"Elo gap was {gap:.0f} points")
    d10, f10 = _rec(row["dog_win_rate_last10"], row["dog_last10_n"]), _rec(row["fav_win_rate_last10"], row["fav_last10_n"])
    if d10 and f10:
        facts.append(f"{row['dog_name']} had won {d10['wins']} of the last {d10['wins'] + d10['losses']}; "
                     f"{row['fav_name']} had won {f10['wins']} of {f10['wins'] + f10['losses']}")
    if not np.isnan(row["margin_diff_last10"]):
        facts.append(f"share of rally points won over the last 10 matches: {(row['dog_point_margin_last10'] + 0.5) * 100:.1f}% "
                     f"vs {(row['fav_point_margin_last10'] + 0.5) * 100:.1f}% for the favorite")
    if row["h2h_n"] > 0:
        w = int(round(row["h2h_dog_win_rate"] * row["h2h_n"]))
        facts.append(f"head-to-head before this match: {row['dog_name']} {w}-{int(row['h2h_n']) - w}")
    if row["dog_came_through_qualifying"] == 1:
        facts.append(f"{row['dog_name']} came through qualifying this week")
    if row["fav_prior_matches"] < 15:
        facts.append(f"the favorite had only {int(row['fav_prior_matches'])} recorded matches, so their Elo was uncertain")
    return {"match_id": row["match_id"], "dog_name": row["dog_name"], "fav_name": row["fav_name"],
            "p_model": _num(row["p_challenger"]), "p_elo": _num(row["p_elo"]),
            "in_elo_top5": bool(row["elo_pick"]), "facts": facts}


def main(url: str | None = None) -> dict:
    metrics = json.loads((config.RESULTS_DIR / "metrics.json").read_text())
    chal = metrics["challenger"]
    rows = load_rows(url)
    preds = pd.read_csv(config.RESULTS_DIR / "holdout_predictions.csv")[["match_id", "p_elo", f"p_{chal}"]]
    hold = rows[rows["split"] == "holdout"].merge(preds, on="match_id").rename(columns={f"p_{chal}": "p_challenger"})
    for c in ["dog_last10_n", "fav_last10_n", "dog_prior_matches", "fav_prior_matches"]:
        hold[c] = pd.to_numeric(hold[c], errors="coerce").astype(float)
    sc = ["tournament_id", "match_date"]
    size = hold.groupby(sc)["match_id"].transform("size")
    demo = hold[(size >= MIN_DEMO) & (size <= MAX_DEMO)].copy()
    demo["elo_pick"] = demo["match_id"].isin(slate_picks(demo, "p_elo", sc)["match_id"])
    demo["model_pick"] = demo["match_id"].isin(slate_picks(demo, "p_challenger", sc)["match_id"])

    slates = []
    for (tid, date), g in demo.groupby(sc, sort=True):
        g = g.sort_values(["discipline", "elo_gap"])
        mp = g[g["model_pick"]]
        cand = mp[~mp["elo_pick"]]
        pick = (cand if len(cand) else mp).assign(edge=lambda x: x["p_challenger"] - x["p_elo"]).sort_values(
            "edge", ascending=False).iloc[0]
        matches = []
        for _, r in g.iterrows():
            matches.append({
                "id": r["match_id"], "discipline": r["discipline"], "round": r["round_stage"],
                "pre": {
                    "underdog": r["dog_name"], "favorite": r["fav_name"],
                    "underdog_elo": int(round(r["dog_elo"])), "favorite_elo": int(round(r["fav_elo"])),
                    "elo_upset_prob": _num(r["p_elo"]), "model_upset_prob": _num(r["p_challenger"]),
                    "underdog_last10": _rec(r["dog_win_rate_last10"], r["dog_last10_n"]),
                    "favorite_last10": _rec(r["fav_win_rate_last10"], r["fav_last10_n"]),
                    "h2h_meetings": int(r["h2h_n"]),
                },
                "elo_pick": bool(r["elo_pick"]), "model_pick": bool(r["model_pick"]),
                "post": {"upset": bool(r["dog_won"]),
                         "winner": r["dog_name"] if r["dog_won"] else r["fav_name"],
                         "retired_or_partial": bool(r["incomplete_score"])},
            })
        slates.append({
            "id": f"{tid}_{pd.Timestamp(date).date()}", "tournament": g["tournament"].iat[0], "tier": g["tier"].iat[0],
            "date": str(pd.Timestamp(date).date()), "n_matches": len(g), "n_upsets": int(g["dog_won"].sum()),
            "elo_hits": int(g.loc[g["elo_pick"], "dog_won"].sum()),
            "model_hits": int(g.loc[g["model_pick"], "dog_won"].sum()),
            "matches": matches, "explain": explain(pick),
        })

    fp = metrics["five_pick"]
    out = {
        "schema_version": 1, "schema": SCHEMA_DOC,
        "title": "Pick Five: a replay of 2025 BWF singles tournament days",
        "upset_definition": "An upset is a win by the player with the lower Elo rating at the start of the match day.",
        "is_replay": True,
        "source": {"name": "SahilMotyar/bwf-match-data (results published by the Badminton World Federation)",
                   "url": config.SOURCE_REPO, "revision": config.SOURCE_REVISION,
                   "terms": "Match results are the property of BWF; the source is a research/hobby redistribution of "
                            "public results with no BWF affiliation. This demo includes only the few fields needed "
                            "to replay selected 2025 slates."},
        "headline": {
            "model_name": "gradient-boosted trees" if chal == "gbt" else "regularized logistic regression",
            "elo_mean": round(fp["elo_mean_upsets_per_5"], 3), "model_mean": round(fp["challenger_mean_upsets_per_5"], 3),
            "difference": round(fp["difference"], 3), "difference_ci95": [round(x, 3) for x in fp["difference_ci95"]],
            "random_mean": round(fp["random_expected_per_5"], 3),
            "display": {  # pre-formatted in Python so every surface shows identical numbers
                "model_mean": f"{fp['challenger_mean_upsets_per_5']:.2f}", "elo_mean": f"{fp['elo_mean_upsets_per_5']:.2f}",
                "random_mean": f"{fp['random_expected_per_5']:.2f}", "difference": f"{fp['difference']:+.2f}",
                "ci_low": f"{fp['difference_ci95'][0]:+.2f}", "ci_high": f"{fp['difference_ci95'][1]:+.2f}"},
            "eligible_slates": fp["eligible_slates"], "eligible_tournaments": fp["eligible_tournaments"],
            "matches": fp["matches_in_eligible_slates"], "season": config.HOLDOUT_SEASON,
        },
        "demo_slate_rule": f"all holdout tournament days with {MIN_DEMO}-{MAX_DEMO} singles matches (outcome-blind)",
        "slates": slates,
    }
    for path in (config.RESULTS_DIR / "pick_five_demo.json", config.DOCS_DATA_DIR / "pick_five_demo.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(f"exported {len(slates)} slates, {sum(s['n_matches'] for s in slates)} matches")
    return out


if __name__ == "__main__":
    main()
