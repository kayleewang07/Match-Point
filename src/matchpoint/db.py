"""Thin PostgreSQL helpers (psycopg 3)."""
from __future__ import annotations

import io
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import psycopg

from . import config


@contextmanager
def connect(url: str | None = None):
    conn = psycopg.connect(url or config.DATABASE_URL)
    try:
        yield conn
    finally:
        conn.close()


def ensure_database(url: str) -> None:
    """Create the database in `url` if it does not exist (used for the test DB)."""
    base, name = url.rsplit("/", 1)
    with psycopg.connect(base + "/postgres", autocommit=True) as c:
        exists = c.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            c.execute(f'CREATE DATABASE "{name}"')


def run_sql_file(conn, path: Path) -> None:
    conn.execute(path.read_text())


def run_checks(conn, path: Path | None = None) -> pd.DataFrame:
    path = path or config.SQL_DIR / "02_checks.sql"
    rows = []
    import re
    for stmt in re.split(r"(?m)^-- @check\s*$", path.read_text()):
        body = "\n".join(l for l in stmt.splitlines() if not l.strip().startswith("--")).strip()
        if body:
            rows.append(conn.execute(body).fetchone())
    return pd.DataFrame(rows, columns=["check_name", "violations"])


def copy_df(conn, table: str, df: pd.DataFrame) -> None:
    cols = ", ".join(df.columns)
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    with conn.cursor().copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')") as cp:
        cp.write(buf.read())


def read_sql(conn, query: str, params=None) -> pd.DataFrame:
    cur = conn.execute(query, params)
    cols = [d.name for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)
