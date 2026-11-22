import numpy as np
import pandas as pd

from matchpoint.evaluate import eligible_slates, paired_cluster_bootstrap, slate_picks, slate_table


def _slates():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(6):
        for d in range(2):
            for m in range(8 if d == 0 else 4):
                rows.append({"match_id": f"m-{t:02d}{d}{m:02d}0000000000", "tournament_id": f"T{t}",
                             "match_date": d, "dog_won": int(rng.random() < 0.3),
                             "p_a": rng.random(), "p_b": rng.random()})
    return pd.DataFrame(rows)


def test_exactly_five_picks_from_same_slate():
    df = eligible_slates(_slates(), ["tournament_id", "match_date"])
    assert df.groupby(["tournament_id", "match_date"]).size().min() >= 6   # 4-match days dropped
    for col in ("p_a", "p_b"):
        picks = slate_picks(df, col, ["tournament_id", "match_date"])
        assert picks.groupby(["tournament_id", "match_date"]).size().eq(5).all()
        top = df.sort_values(col, ascending=False).groupby(["tournament_id", "match_date"]).head(5)
        assert set(picks["match_id"]) == set(top["match_id"])


def test_ties_are_broken_deterministically_without_results():
    df = eligible_slates(_slates(), ["tournament_id", "match_date"]).assign(p_tie=0.5)
    a = slate_picks(df, "p_tie", ["tournament_id", "match_date"])["match_id"].tolist()
    b = slate_picks(df.sample(frac=1, random_state=3), "p_tie", ["tournament_id", "match_date"])["match_id"].tolist()
    assert sorted(a) == sorted(b)


def test_bootstrap_identical_models_give_zero_difference():
    df = eligible_slates(_slates(), ["tournament_id", "match_date"])
    tab = slate_table(df, {"a": "p_a", "b": "p_a"}, ["tournament_id", "match_date"])
    out = paired_cluster_bootstrap(tab, "hits_a", "hits_b", reps=500)
    assert out["diff"] == 0 and out["ci95_diff"] == [0.0, 0.0]
    assert out["n_tournaments"] == 6 and out["n_slates"] == 6
