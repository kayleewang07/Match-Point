"""Assemble one model row per match, oriented to the pre-match Elo underdog."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from . import config, db
from .elo import EloParams, compute_elo, expected, orient_underdog

TIER_LEVEL = {
    "BWF Tour Super 100": 1, "Grand Prix": 1,
    "HSBC BWF World Tour Super 300": 2, "Grand Prix Gold": 2,
    "HSBC BWF World Tour Super 500": 3, "World Superseries": 3,
    "HSBC BWF World Tour Super 750": 4, "World Superseries Premier": 4,
    "HSBC BWF World Tour Super 1000": 5, "Grade 1 – Individual Tournaments": 5,
    "HSBC BWF World Tour Finals": 5,
}

PLAYER_COLS = ["prior_matches", "days_since_last", "matches_365d", "win_rate_365d", "point_share_365d",
               "last10_n", "win_rate_last10", "point_margin_last10", "tournament_matches_before",
               "came_through_qualifying", "at_home"]

# Feature dictionary: name -> (description, availability)
FEATURE_DOC = {
    "elo_gap": ("Favorite Elo minus underdog Elo (>= 0), start of match day", "all matches"),
    "elo_prob_dog": ("Elo-implied probability the underdog wins", "all matches"),
    "elo_tie": ("1 if pre-match Elo was exactly tied (tie policy applied)", "all matches"),
    "dog_elo": ("Underdog pre-match Elo", "all matches"), "fav_elo": ("Favorite pre-match Elo", "all matches"),
    "dog_log_prior": ("log(1 + underdog career matches before today, in this dataset)", "all matches"),
    "fav_log_prior": ("log(1 + favorite career matches before today)", "all matches"),
    "dog_provisional": ("Underdog has < 15 prior matches", "all matches"),
    "fav_provisional": ("Favorite has < 15 prior matches", "all matches"),
    "dog_win_rate_last10": ("Underdog win rate over last <=10 prior matches", "NaN for debutants"),
    "fav_win_rate_last10": ("Favorite win rate over last <=10 prior matches", "NaN for debutants"),
    "form_diff_last10": ("Underdog minus favorite last-10 win rate", "NaN if either is a debutant"),
    "dog_point_margin_last10": ("Underdog mean point share minus 0.5 over last <=10 matches", "NaN for debutants"),
    "fav_point_margin_last10": ("Favorite mean point share minus 0.5 over last <=10 matches", "NaN for debutants"),
    "margin_diff_last10": ("Underdog minus favorite last-10 point margin", "NaN if either is a debutant"),
    "dog_win_rate_365d": ("Underdog win rate in the 365 days before today", "NaN if no matches in window"),
    "fav_win_rate_365d": ("Favorite win rate in the 365 days before today", "NaN if no matches in window"),
    "dog_matches_365d": ("Underdog matches in the 365 days before today", "all matches"),
    "fav_matches_365d": ("Favorite matches in the 365 days before today", "all matches"),
    "dog_days_since_last": ("Days since underdog's previous match (capped at 365)", "NaN for debutants"),
    "fav_days_since_last": ("Days since favorite's previous match (capped at 365)", "NaN for debutants"),
    "dog_tournament_matches_before": ("Underdog matches on earlier days of this tournament", "all matches"),
    "fav_tournament_matches_before": ("Favorite matches on earlier days of this tournament", "all matches"),
    "dog_came_through_qualifying": ("Underdog played qualifying in this tournament on an earlier day", "all matches"),
    "dog_at_home": ("Underdog competing in home country (source flag)", "all matches"),
    "fav_at_home": ("Favorite competing in home country (source flag)", "all matches"),
    "h2h_n": ("Prior head-to-head meetings before today", "all matches (0 = none)"),
    "h2h_dog_win_rate": ("Underdog share of prior head-to-head wins", "NaN when h2h_n = 0"),
    "round_rank": ("Stage: 0 qualifying, 1 R64 ... 6 final", "NaN for 96 blank-round matches"),
    "is_qualification": ("Qualification-round match", "all matches"),
    "tier_level": ("Tournament tier, 1 (Super 100/GP) to 5 (Super 1000/Worlds/Olympics/Finals)", "all matches"),
    "is_ws": ("Women's singles", "all matches"),
}
ELO_ONLY_FEATURES = ["elo_gap", "elo_prob_dog", "elo_tie", "dog_elo", "fav_elo"]
EXPERIENCE_FEATURES = ["dog_log_prior", "fav_log_prior", "dog_provisional", "fav_provisional"]
FORM_FEATURES = ["dog_win_rate_last10", "fav_win_rate_last10", "form_diff_last10",
                 "dog_point_margin_last10", "fav_point_margin_last10", "margin_diff_last10",
                 "dog_win_rate_365d", "fav_win_rate_365d", "dog_matches_365d", "fav_matches_365d",
                 "dog_days_since_last", "fav_days_since_last",
                 "dog_tournament_matches_before", "fav_tournament_matches_before",
                 "dog_came_through_qualifying"]
CONTEXT_FEATURES = ["dog_at_home", "fav_at_home", "h2h_n", "h2h_dog_win_rate", "round_rank",
                    "is_qualification", "tier_level", "is_ws"]
ALL_FEATURES = ELO_ONLY_FEATURES + EXPERIENCE_FEATURES + FORM_FEATURES + CONTEXT_FEATURES
assert set(ALL_FEATURES) == set(FEATURE_DOC)

BASE_QUERY = """
SELECT m.match_id, m.discipline, m.match_date, m.tournament_id, t.name AS tournament, t.tier, t.season,
       m.round_raw, m.round_stage, m.round_rank, m.is_qualification, m.winner_side,
       m.incomplete_score, m.score_raw,
       a.player_id AS player1, b.player_id AS player2,
       pa.display_name AS name1, pb.display_name AS name2,
       {f1}, {f2},
       h.player_lo, h.h2h_prior_matches, h.h2h_prior_lo_wins
FROM matches m
JOIN tournaments t USING (tournament_id)
JOIN match_participants a ON a.match_id = m.match_id AND a.side = 1
JOIN match_participants b ON b.match_id = m.match_id AND b.side = 2
JOIN players pa ON pa.player_id = a.player_id
JOIN players pb ON pb.player_id = b.player_id
JOIN player_match_features fa ON fa.match_id = m.match_id AND fa.player_id = a.player_id
JOIN player_match_features fb ON fb.match_id = m.match_id AND fb.player_id = b.player_id
JOIN h2h_features h ON h.match_id = m.match_id
"""


def load_base(url: str | None = None) -> pd.DataFrame:
    def cols(alias, src, n):
        out = []
        for c in PLAYER_COLS:
            table = src if c == "at_home" else alias
            out.append(f"{table}.{c} AS {c}_{n}")
        return ", ".join(out)
    q = BASE_QUERY.format(f1=cols("fa", "a", 1), f2=cols("fb", "b", 2))
    with db.connect(url) as conn:
        n_matches = conn.execute("SELECT count(*) FROM matches").fetchone()[0]
        df = db.read_sql(conn, q)
    if len(df) != n_matches:
        raise RuntimeError(f"base join changed row count: {len(df)} vs {n_matches} matches")
    for c in df.columns:
        if df[c].dtype == object and c not in ("match_date",):
            try:
                df[c] = pd.to_numeric(df[c])
            except (ValueError, TypeError):
                pass
    df["match_date"] = pd.to_datetime(df["match_date"])
    return df


def elo_log_loss(base: pd.DataFrame, params: EloParams, seasons) -> float:
    e = base[["match_id", "discipline", "match_date", "player1", "player2", "winner_side"]]
    r = compute_elo(e, params).merge(base[["match_id", "season", "winner_side"]], on="match_id")
    r = r[r["season"].isin(seasons)]
    p1 = np.clip(expected(r["elo1_pre"].to_numpy(), r["elo2_pre"].to_numpy()), 1e-6, 1 - 1e-6)
    y = (r["winner_side"] == 1).to_numpy()
    return float(-np.mean(np.where(y, np.log(p1), np.log(1 - p1))))


def tune_elo(base: pd.DataFrame) -> tuple[EloParams, list[dict]]:
    """Grid-search Elo K on TRAINING seasons only (sequential one-step-ahead log loss)."""
    grid = []
    for k, mult in itertools.product([16, 24, 32, 40, 48, 56, 64, 80], [1.0, 1.5, 2.0, 2.5, 3.0]):
        p = EloParams(k=k, provisional_mult=mult)
        grid.append({"k": k, "provisional_mult": mult, "train_log_loss": elo_log_loss(base, p, config.TRAIN_SEASONS)})
    best = min(grid, key=lambda g: g["train_log_loss"])
    return EloParams(k=best["k"], provisional_mult=best["provisional_mult"]), grid


def build_model_rows(base: pd.DataFrame, params: EloParams) -> pd.DataFrame:
    elo = compute_elo(base[["match_id", "discipline", "match_date", "player1", "player2", "winner_side"]], params)
    df = base.merge(elo, on="match_id", how="left", validate="one_to_one")
    s1_dog = orient_underdog(df["elo1_pre"], df["elo2_pre"], df["elo_n1_pre"], df["elo_n2_pre"],
                             df["player1"], df["player2"])
    pick = lambda a, b: np.where(s1_dog, df[a], df[b])  # noqa: E731
    out = pd.DataFrame({
        "match_id": df["match_id"], "discipline": df["discipline"], "match_date": df["match_date"],
        "tournament_id": df["tournament_id"], "tournament": df["tournament"], "tier": df["tier"],
        "season": df["season"], "round_raw": df["round_raw"], "round_stage": df["round_stage"],
        "incomplete_score": df["incomplete_score"],
        "dog_side": np.where(s1_dog, 1, 2),
        "dog_id": pick("player1", "player2"), "fav_id": pick("player2", "player1"),
        "dog_name": pick("name1", "name2"), "fav_name": pick("name2", "name1"),
    })
    out["dog_elo"] = pick("elo1_pre", "elo2_pre").astype(float)
    out["fav_elo"] = pick("elo2_pre", "elo1_pre").astype(float)
    out["elo_gap"] = out["fav_elo"] - out["dog_elo"]
    out["elo_prob_dog"] = expected(out["dog_elo"].to_numpy(), out["fav_elo"].to_numpy())
    out["elo_tie"] = np.isclose(df["elo1_pre"], df["elo2_pre"]).astype(int)
    for c in PLAYER_COLS:
        out[f"dog_{c}"] = pd.to_numeric(pd.Series(pick(f"{c}_1", f"{c}_2")), errors="coerce").astype(float)
        out[f"fav_{c}"] = pd.to_numeric(pd.Series(pick(f"{c}_2", f"{c}_1")), errors="coerce").astype(float)
    out["dog_log_prior"] = np.log1p(out["dog_prior_matches"])
    out["fav_log_prior"] = np.log1p(out["fav_prior_matches"])
    out["dog_provisional"] = (out["dog_prior_matches"] < params.provisional_matches).astype(int)
    out["fav_provisional"] = (out["fav_prior_matches"] < params.provisional_matches).astype(int)
    for side in ("dog", "fav"):
        out[f"{side}_days_since_last"] = out[f"{side}_days_since_last"].clip(upper=365)
    out["form_diff_last10"] = out["dog_win_rate_last10"] - out["fav_win_rate_last10"]
    out["margin_diff_last10"] = out["dog_point_margin_last10"] - out["fav_point_margin_last10"]
    out["h2h_n"] = df["h2h_prior_matches"].astype(int)
    dog_is_lo = out["dog_id"].to_numpy() == df["player_lo"].to_numpy()
    lo_w = df["h2h_prior_lo_wins"].to_numpy()
    dog_w = np.where(dog_is_lo, lo_w, out["h2h_n"] - lo_w)
    out["h2h_dog_win_rate"] = np.where(out["h2h_n"] > 0, dog_w / out["h2h_n"].replace(0, 1), np.nan)
    out["round_rank"] = pd.to_numeric(df["round_rank"], errors="coerce").astype(float)
    out["is_qualification"] = df["is_qualification"].astype(int)
    out["tier_level"] = df["tier"].map(TIER_LEVEL).astype(float)
    out["is_ws"] = (df["discipline"] == "WS").astype(int)
    out["dog_won"] = (df["winner_side"].to_numpy() == out["dog_side"].to_numpy()).astype(int)
    out = out.drop(columns=[c for c in out.columns if c.endswith("_prior_matches") and c.startswith(("dog_", "fav_"))
                            and c not in ("dog_prior_matches", "fav_prior_matches")])
    assert out["match_id"].is_unique
    return out.sort_values(["match_date", "match_id"]).reset_index(drop=True)


def split_of(season: int) -> str:
    if season in config.BURN_IN_SEASONS:
        return "burn_in"
    if season in config.TRAIN_SEASONS:
        return "train"
    if season in config.VALID_SEASONS:
        return "valid"
    if season == config.HOLDOUT_SEASON:
        return "holdout"
    return "excluded_partial"


def main(url: str | None = None) -> pd.DataFrame:
    base = load_base(url)
    params, grid = tune_elo(base)
    print("Elo grid (train-season log loss):")
    print(pd.DataFrame(grid).sort_values("train_log_loss").head(5).to_string(index=False))
    rows = build_model_rows(base, params)
    rows["split"] = rows["season"].map(split_of)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with db.connect(url) as conn, conn.transaction():
        conn.execute("DROP TABLE IF EXISTS model_rows")
        cols = []
        for c, t in rows.dtypes.items():
            sql_t = ("double precision" if t.kind == "f" else "bigint" if t.kind in "iu"
                     else "boolean" if t.kind == "b" else "date" if t.kind == "M" else "text")
            cols.append(f"{c} {sql_t}")
        conn.execute(f"CREATE TABLE model_rows ({', '.join(cols)}, PRIMARY KEY (match_id))")
        out = rows.copy()
        out["match_date"] = out["match_date"].dt.date
        db.copy_df(conn, "model_rows", out)
    (config.RESULTS_DIR / "elo_params.json").write_text(json.dumps(
        {"chosen": params.__dict__, "grid": grid}, indent=2))
    print(rows["split"].value_counts().to_string())
    print("ties:", int(rows["elo_tie"].sum()), " upset rate:", round(rows["dog_won"].mean(), 4))
    return rows


if __name__ == "__main__":
    main()
