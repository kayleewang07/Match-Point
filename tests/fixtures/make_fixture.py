"""Generate the small synthetic fixture used by the tests (no real BWF data).

Run: python tests/fixtures/make_fixture.py
It deliberately includes edge cases: an exact duplicate row, a reused
tournament name across years, a 'QF' label, a retirement score, a name with
irregular whitespace, and one player playing twice on the same day.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent / "raw"
COLS = ["date", "discipline", "tournament", "tier", "round", "host_location", "team1", "team2",
        "winner", "score", "team1_at_home", "team2_at_home"]
TOURNAMENTS = [  # (index id, name, start date, tier, host)
    (9001, "Fixture Open", "2020-03-03", "Grand Prix", "Testville, Freedonia"),
    (9002, "Test Masters 2020", "2020-06-09", "BWF Tour Super 100", "Sampleton, Sylvania"),
    (9003, "Fixture Open", "2021-03-02", "Grand Prix", "Testville, Freedonia"),
    (9004, "Test Masters 2021", "2021-06-08", "BWF Tour Super 100", "Sampleton, Sylvania"),
]
ROUNDS = ["Q Qual. R16", "R16", "QF"]


def score_for(rng, team1_wins: bool) -> str:
    games = []
    for w in ([True, True] if rng.random() < 0.6 else [True, False, True]):
        lose = int(rng.integers(8, 20))
        g = (21, lose) if w else (lose, 21)
        games.append(g if team1_wins else g[::-1])
    return " ".join(f"{a}-{b}" for a, b in games)


def main() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for disc, n_players in (("MS", 12), ("WS", 8)):
        prefix = "Alpha" if disc == "MS" else "Beta"
        names = [f"{prefix}{i:02d} PLAYER" for i in range(n_players)]
        strength = np.linspace(1.0, -1.0, n_players)
        for _, tname, start, tier, host in TOURNAMENTS:
            for d, rnd in enumerate(ROUNDS):
                date = (pd.Timestamp(start) + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
                order = rng.permutation(n_players)
                for a, b in zip(order[::2], order[1::2]):
                    p1 = 1 / (1 + np.exp(-(strength[a] - strength[b]) * 1.5))
                    t1 = rng.random() < p1
                    rows.append([date, disc, tname, tier, rnd, host, names[a], names[b], 1 if t1 else 2,
                                 score_for(rng, t1), "False", "False"])
    df = pd.DataFrame(rows, columns=COLS)
    # edge cases
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)                      # exact duplicate row
    df.loc[3, "team1"] = df.loc[3, "team1"].replace(" ", "  ")                 # whitespace variant
    df.loc[7, "score"] = "21-15 4-2"; df.loc[7, "winner"] = 1                  # retirement
    extra = df.iloc[0].copy(); extra["team2"] = "Alpha99 NEWCOMER"; extra["round"] = "R16"
    df = pd.concat([df, extra.to_frame().T], ignore_index=True)                # same player twice same day
    debut = df.iloc[0].copy(); debut["team1"] = "Alpha98 DEBUT"; debut["team2"] = "Alpha97 DEBUT"
    debut["date"] = "2021-06-10"; debut["tournament"] = "Test Masters 2021"; debut["tier"] = "BWF Tour Super 100"
    df = pd.concat([df, debut.to_frame().T], ignore_index=True)                # Elo tie: two debutants
    HERE.mkdir(parents=True, exist_ok=True)
    for disc, fname in (("MS", "ms.csv"), ("WS", "ws.csv")):
        df[df["discipline"] == disc].sort_values("date", kind="stable").to_csv(HERE / fname, index=False)
    idx = [{"id": i, "name": n, "start_date": f"{s} 00:00:00",
            "end_date": (pd.Timestamp(s) + pd.Timedelta(days=4)).strftime("%Y-%m-%d 00:00:00"),
            "category": t} for i, n, s, t, _ in TOURNAMENTS]
    (HERE / "index.json").write_text(json.dumps(idx, indent=1))
    print(f"wrote {len(df)} rows to {HERE}")


if __name__ == "__main__":
    main()
