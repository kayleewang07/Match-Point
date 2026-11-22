"""Elo cutoff tests (pure Python)."""
import numpy as np
import pandas as pd

from matchpoint.elo import EloParams, compute_elo, orient_underdog


def _matches():
    return pd.DataFrame({
        "match_id": ["a", "b", "c", "d", "e"],
        "discipline": ["MS"] * 4 + ["WS"],
        "match_date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03", "2020-01-01"]),
        "player1": ["X", "X", "Z", "X", "W1"],
        "player2": ["Y", "Z", "Y", "Y", "W2"],
        "winner_side": [1, 1, 1, 2, 1],
    })


def test_same_day_results_do_not_affect_that_days_ratings():
    base = compute_elo(_matches()).set_index("match_id")
    m = _matches(); m.loc[m.match_id == "b", "winner_side"] = 2   # flip one same-day result
    alt = compute_elo(m).set_index("match_id")
    # match c is on the same day as b: its pre-match ratings must be unchanged
    assert np.allclose(base.loc[["b", "c"]], alt.loc[["b", "c"]])
    # ...but the next day does change (the test has power)
    assert not np.isclose(base.loc["d", "elo1_pre"], alt.loc["d", "elo1_pre"])


def test_future_results_do_not_change_earlier_ratings():
    base = compute_elo(_matches()).set_index("match_id")
    m = _matches(); m.loc[m.match_id == "d", "winner_side"] = 1
    m = pd.concat([m, pd.DataFrame({"match_id": ["f"], "discipline": ["MS"], "match_date": [pd.Timestamp("2020-02-01")],
                                    "player1": ["Y"], "player2": ["X"], "winner_side": [1]})])
    alt = compute_elo(m).set_index("match_id")
    assert np.allclose(base.loc[["a", "b", "c", "d"]], alt.loc[["a", "b", "c", "d"]])


def test_separate_pools_by_discipline():
    r = compute_elo(_matches()).set_index("match_id")
    assert r.loc["e", "elo1_pre"] == 1500 and r.loc["e", "elo_n1_pre"] == 0


def test_tie_policy():
    # exact tie, different experience -> fewer prior matches is the underdog
    assert orient_underdog([1500], [1500], [3], [0], ["p1"], ["p2"]).tolist() == [False]
    # exact tie, same experience -> later player_id is the underdog
    assert orient_underdog([1500], [1500], [0], [0], ["b"], ["a"]).tolist() == [True]
    # no tie -> lower Elo
    assert orient_underdog([1400, 1600], [1500, 1500], [9, 9], [9, 9], ["a", "a"], ["b", "b"]).tolist() == [True, False]


def test_provisional_k_is_larger():
    m = _matches().iloc[:1]
    fast = compute_elo(pd.concat([m, m.assign(match_id="z", match_date=pd.Timestamp("2020-01-05"))]),
                       EloParams(k=32, provisional_mult=2)).set_index("match_id")
    slow = compute_elo(pd.concat([m, m.assign(match_id="z", match_date=pd.Timestamp("2020-01-05"))]),
                       EloParams(k=32, provisional_mult=1)).set_index("match_id")
    assert fast.loc["z", "elo1_pre"] - 1500 == 2 * (slow.loc["z", "elo1_pre"] - 1500)
