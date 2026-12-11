"""Tableau export: banding, joins, pick flags and the cross-check against results/."""
import numpy as np
import pandas as pd
import pytest

from matchpoint import config
from matchpoint.export_tableau import (
    attach_predictions,
    build_calibration,
    build_matches,
    build_slates,
    build_upset_rates,
    check_against_results,
    gap_band,
)


def _rows(n_days: int = 2, per_day: int = 7, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    gap = rng.uniform(0, 500, n)
    return pd.DataFrame({
        "match_id": [f"m-{i:016x}" for i in range(n)],
        "split": "holdout",
        "season": 2025,
        "match_date": pd.to_datetime(np.repeat(pd.date_range("2025-03-01", periods=n_days), per_day)),
        "tournament_id": "bwf-1",
        "tournament": "Test Open 2025",
        "tier": "Super 300",
        "tier_level": 2.0,
        "round_stage": "R16",
        "discipline": np.where(np.arange(n) % 2 == 0, "MS", "WS"),
        "dog_name": "Dog", "fav_name": "Fav",
        "elo_gap": gap,
        "elo_prob_dog": 1 / (1 + 10 ** (gap / 400)),
        "dog_won": rng.integers(0, 2, n).astype(float),
    })


def _preds(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"match_id": rows["match_id"], "p_elo": rows["elo_prob_dog"],
                         "p_gbt": rows["elo_prob_dog"][::-1].to_numpy(), "p_logreg": 0.3})


def test_gap_bands_cover_edges_and_sort_as_text():
    bands = gap_band(pd.Series([0, 24.9, 25, 99.9, 100, 399.9, 400, 2000]))
    assert bands.tolist() == ["01 0-25", "01 0-25", "02 25-50", "03 50-100", "04 100-150",
                              "07 300-400", "08 400+", "08 400+"]
    assert sorted(bands.unique()) == list(bands.unique())


def test_attach_predictions_rejects_missing_rows_and_mismatched_elo():
    rows = _rows()
    preds = _preds(rows)
    assert len(attach_predictions(rows, preds, "gbt")) == len(rows)
    with pytest.raises(ValueError, match="no matching row"):
        attach_predictions(rows.iloc[1:], preds, "gbt")
    with pytest.raises(ValueError, match="disagree"):
        attach_predictions(rows, preds.assign(p_elo=preds["p_elo"] + 0.01), "gbt")


def test_each_list_picks_exactly_five_per_eligible_slate_and_names_are_optional():
    scored = attach_predictions(_rows(), _preds(_rows()), "gbt")
    public = build_matches(scored, include_names=False)
    private = build_matches(scored, include_names=True)
    assert "dog_name" not in public.columns and "fav_name" not in public.columns
    assert {"dog_name", "fav_name"} <= set(private.columns)
    per_day = public.groupby("match_date")[["elo_pick", "model_pick"]].sum()
    assert (per_day == 5).all().all()


def test_small_slates_are_not_eligible():
    rows = _rows(n_days=1, per_day=config.MIN_SLATE_SIZE - 1)
    scored = attach_predictions(rows, _preds(rows), "gbt")
    out = build_matches(scored, include_names=False)
    assert not out[["on_eligible_slate", "elo_pick", "model_pick"]].any().any()
    assert build_slates(scored).empty


def test_slates_count_hits_from_picked_matches():
    rows = _rows()
    scored = attach_predictions(rows, _preds(rows), "gbt")
    slates = build_slates(scored)
    matches = build_matches(scored, include_names=False)
    assert slates["hits_elo"].sum() == matches.loc[matches["elo_pick"], "upset"].sum()
    assert slates["hits_model"].sum() == matches.loc[matches["model_pick"], "upset"].sum()
    assert slates["slate_number"].tolist() == [1, 2]


def test_upset_rates_and_calibration_add_up():
    rows = _rows(n_days=3)
    rates = build_upset_rates(rows)
    assert rates["matches"].sum() == len(rows)
    assert rates["upsets"].sum() == rows["dog_won"].sum()
    calib = build_calibration(attach_predictions(rows, _preds(rows), "gbt"))
    assert (calib.groupby("model")["matches"].sum() == len(rows)).all()


def test_check_against_results_catches_disagreement(tmp_path):
    rows = _rows()
    slates = build_slates(attach_predictions(rows, _preds(rows), "gbt"))
    ref = slates.rename(columns={"hits_model": "hits_challenger"})
    ref.to_csv(tmp_path / "holdout_slates.csv", index=False)
    check_against_results(slates, tmp_path)
    ref.assign(hits_elo=ref["hits_elo"] + 1).to_csv(tmp_path / "holdout_slates.csv", index=False)
    with pytest.raises(ValueError, match="hits_elo"):
        check_against_results(slates, tmp_path)
