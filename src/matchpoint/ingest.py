"""Load parsed frames into PostgreSQL. Safe to rerun: one transaction rebuilds all
tables, then runs the integrity checks; any violation rolls everything back."""
from __future__ import annotations

import json

import pandas as pd

from . import config, db
from .parse import Parsed, parse


class IntegrityError(RuntimeError):
    pass


def load(parsed: Parsed, url: str | None = None, verbose: bool = True) -> pd.DataFrame:
    with db.connect(url) as conn:
        with conn.transaction():
            db.run_sql_file(conn, config.SQL_DIR / "01_schema.sql")
            db.copy_df(conn, "tournaments", parsed.tournaments)
            db.copy_df(conn, "players", parsed.players)
            db.copy_df(conn, "matches", parsed.matches)
            db.copy_df(conn, "match_participants", parsed.participants)
            checks = db.run_checks(conn)
            if verbose:
                print(checks.to_string(index=False))
            bad = checks[checks["violations"] > 0]
            if len(bad):
                raise IntegrityError(f"integrity checks failed:\n{bad.to_string(index=False)}")
    return checks


def build_features(url: str | None = None) -> None:
    with db.connect(url) as conn:
        with conn.transaction():
            db.run_sql_file(conn, config.SQL_DIR / "03_features.sql")
            n_part = conn.execute("SELECT count(*) FROM match_participants").fetchone()[0]
            n_feat = conn.execute("SELECT count(*) FROM player_match_features").fetchone()[0]
            n_m = conn.execute("SELECT count(*) FROM matches").fetchone()[0]
            n_h = conn.execute("SELECT count(*) FROM h2h_features").fetchone()[0]
            if n_part != n_feat or n_m != n_h:
                raise IntegrityError(f"feature joins changed row counts: participants={n_part} "
                                     f"features={n_feat} matches={n_m} h2h={n_h}")


def main() -> None:
    parsed = parse()
    print(json.dumps(parsed.audit, indent=2))
    load(parsed)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "ingest_audit.json").write_text(json.dumps(parsed.audit, indent=2))
    build_features()
    print("ingestion + features complete")


if __name__ == "__main__":
    main()
