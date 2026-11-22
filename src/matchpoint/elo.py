"""Chronological Elo with separate pools for men's and women's singles.

Cutoff rule: the source records match dates but not the order of matches
within a day. All ratings are therefore frozen at the start of each day; every
match on day D is predicted from the same snapshot, and the day's rating
changes are summed and applied only after the whole day is predicted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

INITIAL_RATING = 1500.0


@dataclass(frozen=True)
class EloParams:
    k: float = 32.0
    provisional_matches: int = 15      # players with fewer prior matches get a larger K
    provisional_mult: float = 1.5


def expected(r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))


def compute_elo(matches: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """matches needs: match_id, discipline, match_date, player1, player2, winner_side.

    Returns one row per match with pre-match ratings and prior-match counts.
    """
    df = matches.sort_values(["discipline", "match_date", "match_id"]).reset_index(drop=True)
    out_r1 = np.empty(len(df)); out_r2 = np.empty(len(df))
    out_n1 = np.empty(len(df), dtype=int); out_n2 = np.empty(len(df), dtype=int)

    for disc, g in df.groupby("discipline", sort=False):          # separate rating pools
        rating: dict[str, float] = {}
        count: dict[str, int] = {}
        for _, day in g.groupby("match_date", sort=True):
            idx = day.index.to_numpy()
            p1 = day["player1"].to_numpy(); p2 = day["player2"].to_numpy()
            r1 = np.array([rating.get(p, INITIAL_RATING) for p in p1])
            r2 = np.array([rating.get(p, INITIAL_RATING) for p in p2])
            n1 = np.array([count.get(p, 0) for p in p1])
            n2 = np.array([count.get(p, 0) for p in p2])
            out_r1[idx], out_r2[idx], out_n1[idx], out_n2[idx] = r1, r2, n1, n2  # frozen snapshot

            s1 = (day["winner_side"].to_numpy() == 1).astype(float)
            e1 = expected(r1, r2)
            k1 = params.k * np.where(n1 < params.provisional_matches, params.provisional_mult, 1.0)
            k2 = params.k * np.where(n2 < params.provisional_matches, params.provisional_mult, 1.0)
            delta: dict[str, float] = {}
            for a, b, d1, d2 in zip(p1, p2, k1 * (s1 - e1), k2 * ((1 - s1) - (1 - e1))):
                delta[a] = delta.get(a, 0.0) + d1
                delta[b] = delta.get(b, 0.0) + d2
            for p, d in delta.items():                              # apply after the day
                rating[p] = rating.get(p, INITIAL_RATING) + d
            for p in np.concatenate([p1, p2]):
                count[p] = count.get(p, 0) + 1

    return pd.DataFrame({
        "match_id": df["match_id"], "elo1_pre": out_r1, "elo2_pre": out_r2,
        "elo_n1_pre": out_n1, "elo_n2_pre": out_n2,
    })


def orient_underdog(elo1, elo2, n1, n2, pid1, pid2) -> np.ndarray:
    """Return True where side 1 is the Elo underdog.

    Tie policy (exact equal pre-match Elo, e.g. two debutants at 1500):
      1. the player with fewer prior matches is the underdog;
      2. if still tied, the player whose player_id sorts later is the underdog.
    The rule never looks at the result and is applied identically for every model.
    """
    elo1, elo2 = np.asarray(elo1), np.asarray(elo2)
    n1, n2 = np.asarray(n1), np.asarray(n2)
    pid1, pid2 = np.asarray(pid1, dtype=object), np.asarray(pid2, dtype=object)
    tie = np.isclose(elo1, elo2, rtol=0, atol=1e-9)
    side1 = elo1 < elo2
    side1 = np.where(tie & (n1 != n2), n1 < n2, side1)
    side1 = np.where(tie & (n1 == n2), pid1 > pid2, side1)
    return side1.astype(bool)
