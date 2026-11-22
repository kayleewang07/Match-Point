"""Project paths and settings."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SQL_DIR = ROOT / "sql"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
DOCS_DATA_DIR = ROOT / "docs" / "data"

SOURCE_REPO = "https://github.com/SahilMotyar/bwf-match-data"
SOURCE_REVISION = "0a6899162bf4b9639b76dcdbc0dca4c5d4800664"
SINGLES_FILES = {"MS": "ms.csv", "WS": "ws.csv"}


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip() and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()
DATABASE_URL = os.environ.get(
    "MATCHPOINT_DATABASE_URL", "postgresql://matchpoint:matchpoint@localhost:5544/matchpoint"
)
TEST_DATABASE_URL = os.environ.get(
    "MATCHPOINT_TEST_DATABASE_URL", "postgresql://matchpoint:matchpoint@localhost:5544/matchpoint_test"
)

# Season split (see README "Evaluation design")
BURN_IN_SEASONS = [2007]                 # Elo warm-up only, never used for training rows
TRAIN_SEASONS = list(range(2008, 2023))  # 2008-2022
VALID_SEASONS = [2023, 2024]
HOLDOUT_SEASON = 2025                    # latest complete season; 2026 is partial (to July)

PICKS_PER_SLATE = 5
MIN_SLATE_SIZE = 6                       # a slate needs > 5 matches for ranking to matter
BOOTSTRAP_REPS = 10_000
RANDOM_SEED = 20251
