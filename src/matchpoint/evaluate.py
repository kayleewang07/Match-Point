"""Retrospective five-pick scouting simulation on the held-out season.

A *slate* is one tournament day (men's + women's singles together): the set of
singles matches actually played that day. Every model ranks the same slate by
predicted underdog-win probability and gets exactly five picks. Fixture
announcement times are not in the source, so the slate is the *observed* set of
matches -- this is a retrospective simulation, not a live test.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .modeling import load_rows, metrics  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_MODEL, C_ELO, C_YOU = "#2a78d6", "#eb6834", "#1baf7a"


def tiebreak_key(match_ids: pd.Series) -> pd.Series:
    """Deterministic, result-blind tie-break for equal scores."""
    return match_ids.map(lambda s: int(s[2:10], 16))


def slate_picks(df: pd.DataFrame, score_col: str, slate_cols, k: int = config.PICKS_PER_SLATE) -> pd.DataFrame:
    """Top-k matches per slate by score (descending). Returns picked rows."""
    d = df.assign(_tb=tiebreak_key(df["match_id"]))
    d = d.sort_values(slate_cols + [score_col, "_tb"], ascending=[True] * len(slate_cols) + [False, True])
    return d.groupby(slate_cols, sort=False).head(k).drop(columns="_tb")


def eligible_slates(df: pd.DataFrame, slate_cols, min_size: int = config.MIN_SLATE_SIZE) -> pd.DataFrame:
    size = df.groupby(slate_cols)["match_id"].transform("size")
    return df[size >= min_size]


def slate_table(df: pd.DataFrame, score_cols: dict, slate_cols) -> pd.DataFrame:
    """One row per slate: hits for each model, slate size, upset count."""
    g = df.groupby(slate_cols)
    tab = g.agg(n_matches=("match_id", "size"), n_upsets=("dog_won", "sum")).reset_index()
    for name, col in score_cols.items():
        hits = slate_picks(df, col, slate_cols).groupby(slate_cols)["dog_won"].sum().rename(f"hits_{name}")
        tab = tab.merge(hits.reset_index(), on=slate_cols, how="left")
    tab["random_expected"] = config.PICKS_PER_SLATE * tab["n_upsets"] / tab["n_matches"]
    tab["oracle"] = np.minimum(config.PICKS_PER_SLATE, tab["n_upsets"])
    return tab


def paired_cluster_bootstrap(tab: pd.DataFrame, a: str, b: str, reps: int = config.BOOTSTRAP_REPS,
                             seed: int = config.RANDOM_SEED) -> dict:
    """Mean hits per slate for a, b and a-b; resample whole tournaments (all their days kept together)."""
    per_t = tab.groupby("tournament_id").agg(n=("n_matches", "size"), ha=(a, "sum"), hb=(b, "sum"))
    n, ha, hb = per_t["n"].to_numpy(), per_t["ha"].to_numpy(), per_t["hb"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_t), size=(reps, len(per_t)))
    tot = n[idx].sum(1)
    ma, mb = ha[idx].sum(1) / tot, hb[idx].sum(1) / tot
    diff = ma - mb
    point_a, point_b = ha.sum() / n.sum(), hb.sum() / n.sum()
    return {
        "mean_a": float(point_a), "mean_b": float(point_b), "diff": float(point_a - point_b),
        "ci95_a": np.percentile(ma, [2.5, 97.5]).tolist(), "ci95_b": np.percentile(mb, [2.5, 97.5]).tolist(),
        "ci95_diff": np.percentile(diff, [2.5, 97.5]).tolist(),
        "share_reps_a_better": float((diff > 0).mean()),
        "n_tournaments": int(len(per_t)), "n_slates": int(n.sum()), "reps": reps, "seed": seed,
    }


def calibration_plot(df, cols: dict, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot([0, 0.75], [0, 0.75], color=INK2, lw=1, ls=(0, (4, 3)), label="Perfect calibration")
    for (label, col), color in zip(cols.items(), [C_ELO, C_MODEL]):
        b = pd.qcut(df[col], 10, duplicates="drop")
        g = df.groupby(b, observed=True).agg(p=(col, "mean"), y=("dog_won", "mean"), n=("dog_won", "size"))
        se = np.sqrt(g["y"] * (1 - g["y"]) / g["n"])
        ax.errorbar(g["p"], g["y"], yerr=1.96 * se, color=color, lw=2, marker="o", ms=6, capsize=0,
                    elinewidth=1, label=label, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xlim(0, 0.75); ax.set_ylim(0, 0.75)
    ax.set_xlabel("Predicted probability the Elo underdog wins (decile mean)", color=INK2)
    ax.set_ylabel("Observed underdog win rate", color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout(); fig.savefig(path, facecolor=SURFACE); plt.close(fig)


def headline_plot(boot: dict, random_mean: float, path):
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels = ["Random 5 picks (expected)", "Elo baseline", "GBT model (challenger)"]
    vals = [random_mean, boot["mean_b"], boot["mean_a"]]
    cis = [None, boot["ci95_b"], boot["ci95_a"]]
    colors = ["#bdbcb6", C_ELO, C_MODEL]
    y = np.arange(3)
    ax.barh(y, vals, color=colors, height=0.55)
    for i, (v, ci) in enumerate(zip(vals, cis)):
        if ci:
            ax.plot(ci, [i, i], color=INK, lw=1.2)
        ax.text(v + 0.04 if not ci else ci[1] + 0.04, i, f"{v:.2f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, labels, color=INK)
    ax.set_xlim(0, max(boot["ci95_a"][1], boot["ci95_b"][1]) * 1.18)
    ax.set_xlabel("Mean actual upsets caught per 5 picks (2025 holdout, 95% CI)", color=INK2)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=INK2, left=False)
    fig.tight_layout(); fig.savefig(path, facecolor=SURFACE); plt.close(fig)


def main(url: str | None = None) -> dict:
    rows = load_rows(url)
    sel = json.loads((config.RESULTS_DIR / "model_selection.json").read_text())
    challenger = sel["challenger"]
    preds = pd.read_csv(config.RESULTS_DIR / "holdout_predictions.csv")
    hold = rows[rows["split"] == "holdout"].merge(preds, on="match_id", validate="one_to_one")
    assert len(hold) == (rows["split"] == "holdout").sum()
    pcol = f"p_{challenger}"
    hold["p_challenger"] = hold[pcol]

    slate_cols = ["tournament_id", "match_date"]
    elig = eligible_slates(hold, slate_cols)
    tab = slate_table(elig, {"elo": "p_elo", "challenger": "p_challenger"}, slate_cols)
    boot = paired_cluster_bootstrap(tab, "hits_challenger", "hits_elo")

    # same slate rules applied to the validation season (model fit on train) -- selection diagnostic
    vpreds = pd.read_csv(config.RESULTS_DIR / "valid_predictions.csv")
    val = rows[rows["split"] == "valid"].merge(vpreds, on="match_id")
    vtab = slate_table(eligible_slates(val, slate_cols), {"elo": "p_elo", "challenger": pcol}, slate_cols)
    vboot = paired_cluster_bootstrap(vtab, "hits_challenger", "hits_elo")

    # per discipline: discipline-day slates
    per_disc = {}
    for disc, d in hold.groupby("discipline"):
        e = eligible_slates(d, slate_cols)
        t = slate_table(e, {"elo": "p_elo", "challenger": "p_challenger"}, slate_cols)
        b = paired_cluster_bootstrap(t, "hits_challenger", "hits_elo")
        per_disc[disc] = {
            "n_matches": int(len(d)), "upset_rate": float(d["dog_won"].mean()),
            "elo": metrics(d["dog_won"], d["p_elo"]), "challenger": metrics(d["dog_won"], d["p_challenger"]),
            "five_pick": {"eligible_slates": int(len(t)), "matches_in_slates": int(t["n_matches"].sum()),
                          "elo_mean": b["mean_b"], "challenger_mean": b["mean_a"], "diff": b["diff"],
                          "ci95_diff": b["ci95_diff"], "n_tournaments": b["n_tournaments"]},
        }

    # ablation on the same holdout slates
    abl = {}
    for name in sel["ablation"]:
        t = slate_table(elig, {"elo": "p_elo", "m": f"p_abl_{name}"}, slate_cols)
        b = paired_cluster_bootstrap(t, "hits_m", "hits_elo", reps=2000)
        abl[name] = {"holdout": metrics(hold["dog_won"], hold[f"p_abl_{name}"]),
                     "valid": sel["ablation"][name]["valid"],
                     "holdout_five_pick_mean": b["mean_a"], "diff_vs_elo": b["diff"], "ci95_diff_vs_elo": b["ci95_diff"]}

    overlap = (slate_picks(elig, "p_elo", slate_cols)["match_id"].isin(
        slate_picks(elig, "p_challenger", slate_cols)["match_id"])).mean()

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    calibration_plot(hold, {"Elo baseline": "p_elo", f"Challenger ({challenger})": "p_challenger"},
                     config.FIGURES_DIR / "calibration_holdout.png", "Calibration on the 2025 holdout")
    headline_plot(boot, float(tab["random_expected"].mean()), config.FIGURES_DIR / "five_pick_headline.png")

    results = {
        "question": "Before a tournament day starts, which five singles matches should a scout prioritize to see the most upsets?",
        "evaluation_type": "retrospective simulation on observed tournament-day slates (fixture announcement times unverified)",
        "source": {"repo": config.SOURCE_REPO, "revision": config.SOURCE_REVISION},
        "splits": {"burn_in": config.BURN_IN_SEASONS, "train": [config.TRAIN_SEASONS[0], config.TRAIN_SEASONS[-1]],
                   "valid": config.VALID_SEASONS, "holdout": config.HOLDOUT_SEASON,
                   "rows": {k: int(v) for k, v in rows["split"].value_counts().items()}},
        "upset_definition": "the player with the lower pre-match Elo (start of match day) wins; ties broken by fewer prior matches, then player_id",
        "challenger": challenger,
        "challenger_params": sel["tuned"][challenger]["params"],
        "holdout": {
            "n_matches": int(len(hold)), "upset_rate": float(hold["dog_won"].mean()),
            "elo": metrics(hold["dog_won"], hold["p_elo"]),
            "challenger": metrics(hold["dog_won"], hold["p_challenger"]),
            "logreg": metrics(hold["dog_won"], hold["p_logreg"]),
            "gbt": metrics(hold["dog_won"], hold["p_gbt"]),
        },
        "five_pick": {
            "slate_definition": "one tournament day, MS + WS together; eligible if >= %d matches" % config.MIN_SLATE_SIZE,
            "picks_per_slate": config.PICKS_PER_SLATE,
            "all_slates": int(hold.groupby(slate_cols).ngroups),
            "eligible_slates": int(len(tab)),
            "eligible_tournaments": boot["n_tournaments"],
            "matches_in_eligible_slates": int(tab["n_matches"].sum()),
            "share_of_holdout_matches": float(tab["n_matches"].sum() / len(hold)),
            "upsets_in_eligible_slates": int(tab["n_upsets"].sum()),
            "elo_mean_upsets_per_5": boot["mean_b"], "elo_ci95": boot["ci95_b"],
            "challenger_mean_upsets_per_5": boot["mean_a"], "challenger_ci95": boot["ci95_a"],
            "difference": boot["diff"], "difference_ci95": boot["ci95_diff"],
            "bootstrap": {"unit": "tournament (all its days kept together), paired", "reps": boot["reps"],
                          "share_reps_challenger_better": boot["share_reps_a_better"]},
            "random_expected_per_5": float(tab["random_expected"].mean()),
            "oracle_per_5": float(tab["oracle"].mean()),
            "total_hits": {"elo": int(tab["hits_elo"].sum()), "challenger": int(tab["hits_challenger"].sum())},
            "slates_challenger_better": int((tab["hits_challenger"] > tab["hits_elo"]).sum()),
            "slates_tied": int((tab["hits_challenger"] == tab["hits_elo"]).sum()),
            "slates_elo_better": int((tab["hits_challenger"] < tab["hits_elo"]).sum()),
            "pick_overlap_share": float(overlap),
        },
        "validation_five_pick": {"eligible_slates": vboot["n_slates"], "elo_mean": vboot["mean_b"],
                                 "challenger_mean": vboot["mean_a"], "diff": vboot["diff"], "ci95_diff": vboot["ci95_diff"]},
        "by_discipline": per_disc,
        "ablation": abl,
    }
    tab.to_csv(config.RESULTS_DIR / "holdout_slates.csv", index=False)
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    fp = results["five_pick"]
    print(f"Holdout slates: {fp['eligible_slates']} ({fp['matches_in_eligible_slates']} matches, "
          f"{fp['eligible_tournaments']} tournaments)")
    print(f"Elo {fp['elo_mean_upsets_per_5']:.3f} | {challenger} {fp['challenger_mean_upsets_per_5']:.3f} | "
          f"diff {fp['difference']:+.3f} CI {np.round(fp['difference_ci95'], 3)}")
    print("holdout", json.dumps(results["holdout"], indent=1))
    return results


if __name__ == "__main__":
    main()
