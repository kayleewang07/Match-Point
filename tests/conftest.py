from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from matchpoint import config, db
from matchpoint.parse import parse, read_raw

FIXTURE_RAW = Path(__file__).parent / "fixtures" / "raw"


@pytest.fixture
def raw_fixture() -> pd.DataFrame:
    return read_raw(FIXTURE_RAW)


@pytest.fixture
def parsed_fixture(raw_fixture):
    return parse(raw=raw_fixture, index_path=FIXTURE_RAW / "index.json")


@pytest.fixture(scope="session")
def test_db_url() -> str:
    url = config.TEST_DATABASE_URL
    try:
        db.ensure_database(url)
        with db.connect(url) as c:
            c.execute("SELECT 1")
    except Exception as e:  # pragma: no cover - depends on local services
        pytest.skip(f"test PostgreSQL not available ({e}); run `docker compose up -d`")
    return url


def flip_results(raw: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """Swap the winner and mirror the score for the masked rows."""
    out = raw.copy()
    out.loc[mask, "winner"] = out.loc[mask, "winner"].map({"1": "2", "2": "1"})
    out.loc[mask, "score"] = out.loc[mask, "score"].map(
        lambda s: " ".join("-".join(g.split("-")[::-1]) for g in s.split()))
    return out
