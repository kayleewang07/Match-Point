"""PostgreSQL pipeline tests on the synthetic fixture: integrity checks,
rerun safety, and the prediction-cutoff (no-leakage) regression tests."""
import numpy as np
import pandas as pd
import pytest

from matchpoint import db
from matchpoint.elo import EloParams
from matchpoint.features import ALL_FEATURES, build_model_rows, load_base
from matchpoint.ingest import build_features, load
from matchpoint.modeling import FORBIDDEN
from matchpoint.parse import parse

from .conftest import FIXTURE_RAW, flip_results

COMPARE = ALL_FEATURES + ["dog_id", "fav_id", "dog_elo", "fav_elo"]


def run_pipeline(raw: pd.DataFrame, url: str) -> pd.DataFrame:
    parsed = parse(raw=raw, index_path=FIXTURE_RAW / "index.json")
    load(parsed, url, verbose=False)
    build_features(url)
    return build_model_rows(load_base(url), EloParams()).set_index("match_id")


def assert_same_features(a: pd.DataFrame, b: pd.DataFrame, ids) -> None:
    left, right = a.loc[ids, COMPARE], b.loc[ids, COMPARE]
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def test_checks_pass_and_rerun_is_idempotent(raw_fixture, test_db_url):
    first = run_pipeline(raw_fixture, test_db_url)
    second = run_pipeline(raw_fixture, test_db_url)
    pd.testing.assert_frame_equal(first, second)
    with db.connect(test_db_url) as c:
        checks = db.run_checks(c)
        assert (checks["violations"] == 0).all(), checks
        n = c.execute("SELECT count(*) FROM matches").fetchone()[0]
    assert n == len(first)


def test_failed_load_rolls_back(raw_fixture, test_db_url):
    run_pipeline(raw_fixture, test_db_url)
    bad = parse(raw=raw_fixture, index_path=FIXTURE_RAW / "index.json")
    bad.participants.loc[bad.participants.index[1], "player_id"] = "MS-doesnotexist"
    with pytest.raises(Exception):
        load(bad, test_db_url, verbose=False)
    with db.connect(test_db_url) as c:   # previous good load is still there
        assert c.execute("SELECT count(*) FROM matches").fetchone()[0] > 0
        assert (db.run_checks(c)["violations"] == 0).all()


def test_changing_future_results_leaves_earlier_features_unchanged(raw_fixture, test_db_url):
    cutoff = "2021-01-01"
    base = run_pipeline(raw_fixture, test_db_url)
    future = raw_fixture["date"] >= cutoff
    changed = flip_results(raw_fixture, future)
    alt = run_pipeline(changed, test_db_url)
    earlier = base.index[base["match_date"] < cutoff]
    later = base.index[base["match_date"] >= cutoff]
    assert len(earlier) > 20
    assert_same_features(base, alt, earlier)
    # sanity: the perturbation did change later rows, so the test can fail
    assert not base.loc[later, "dog_won"].equals(alt.loc[later, "dog_won"]) or \
        not np.allclose(base.loc[later, "dog_elo"], alt.loc[later, "dog_elo"])


def test_same_day_results_do_not_affect_that_days_features(raw_fixture, test_db_url):
    day = "2020-06-10"
    base = run_pipeline(raw_fixture, test_db_url)
    one = raw_fixture.index[(raw_fixture["date"] == day) & (raw_fixture["discipline"] == "MS")][:1]
    alt = run_pipeline(flip_results(raw_fixture, raw_fixture.index.isin(one)), test_db_url)
    same_day_or_before = base.index[base["match_date"] <= day]
    assert (base.loc[base["match_date"] == day].shape[0]) >= 6
    assert_same_features(base, alt, same_day_or_before)
    nxt = base.index[base["match_date"] > day]
    assert not base.loc[nxt, COMPARE].equals(alt.loc[nxt, COMPARE])


def test_no_outcome_columns_in_feature_list():
    assert not set(ALL_FEATURES) & FORBIDDEN
    assert not any(k in f for f in ALL_FEATURES for k in ("score", "winner", "won", "duration", "rank_after"))


def test_debutant_features_are_missing_not_zero(raw_fixture, test_db_url):
    rows = run_pipeline(raw_fixture, test_db_url)
    debut = rows[rows["dog_name"].str.contains("DEBUT")]
    assert len(debut) == 1
    r = debut.iloc[0]
    assert r["elo_tie"] == 1 and r["dog_prior_matches"] == 0 and np.isnan(r["dog_win_rate_last10"])
    assert r["dog_provisional"] == 1 and r["h2h_n"] == 0 and np.isnan(r["h2h_dog_win_rate"])
