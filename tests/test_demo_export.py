"""The published demo must agree with the evaluation output and never leak results pre-reveal."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "results" / "pick_five_demo.json"
pytestmark = pytest.mark.skipif(not DEMO.exists(), reason="run the pipeline first (make pipeline)")


@pytest.fixture(scope="module")
def demo():
    return json.loads(DEMO.read_text())


def test_docs_copy_is_identical(demo):
    assert json.loads((ROOT / "docs" / "data" / "pick_five_demo.json").read_text()) == demo


def test_headline_matches_metrics(demo):
    fp = json.loads((ROOT / "results" / "metrics.json").read_text())["five_pick"]
    h = demo["headline"]
    assert h["display"]["model_mean"] == f"{fp['challenger_mean_upsets_per_5']:.2f}"
    assert h["display"]["elo_mean"] == f"{fp['elo_mean_upsets_per_5']:.2f}"
    assert h["display"]["random_mean"] == f"{fp['random_expected_per_5']:.2f}"
    assert h["display"]["ci_low"] == f"{fp['difference_ci95'][0]:+.2f}"
    assert h["eligible_slates"] == fp["eligible_slates"]


def test_slate_hits_match_evaluation_table(demo):
    tab = pd.read_csv(ROOT / "results" / "holdout_slates.csv")
    tab["id"] = tab["tournament_id"] + "_" + tab["match_date"].astype(str).str[:10]
    tab = tab.set_index("id")
    for s in demo["slates"]:
        assert s["n_matches"] >= 5
        assert sum(m["elo_pick"] for m in s["matches"]) == 5
        assert sum(m["model_pick"] for m in s["matches"]) == 5
        assert s["elo_hits"] == tab.loc[s["id"], "hits_elo"]
        assert s["model_hits"] == tab.loc[s["id"], "hits_challenger"]
        assert s["elo_hits"] == sum(m["post"]["upset"] for m in s["matches"] if m["elo_pick"])


def test_pre_reveal_fields_have_no_outcome(demo):
    for s in demo["slates"]:
        for m in s["matches"]:
            assert set(m["pre"]) == {"underdog", "favorite", "underdog_elo", "favorite_elo", "elo_upset_prob",
                                     "model_upset_prob", "underdog_last10", "favorite_last10", "h2h_meetings"}


def test_static_site_uses_relative_paths():
    html = (ROOT / "docs" / "index.html").read_text()
    js = (ROOT / "docs" / "app.js").read_text()
    for ref in re.findall(r'(?:src|href)="([^"#]+)"', html):
        assert not ref.startswith("/"), ref
    assert 'fetch("data/pick_five_demo.json")' in js
