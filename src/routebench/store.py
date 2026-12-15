"""SQLite storage. Analysis queries live as plain .sql files in the repo's sql/ folder."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .dataset import Item

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript((SQL_DIR / "schema.sql").read_text())
    return con


def query(con: sqlite3.Connection, name: str, **params) -> pd.DataFrame:
    sql = (SQL_DIR / f"{name}.sql").read_text()
    return pd.read_sql_query(sql, con, params=params)


def save_prompts(con: sqlite3.Connection, items: list[Item]) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO prompts VALUES (?,?,?,?,?,?,?)",
        [(it.id, it.split, it.category, it.difficulty, it.answer_type, it.prompt,
          json.dumps(it.reference, ensure_ascii=False)) for it in items],
    )
    con.commit()


def clear_run(con: sqlite3.Connection, run_id: str) -> None:
    for table in ("responses", "strategy_results", "run_info"):
        con.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
    con.commit()


def save_run_info(con: sqlite3.Connection, run_id: str, info: dict) -> None:
    con.execute("INSERT OR REPLACE INTO run_info VALUES (?,?,?)",
                (run_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(info)))
    con.commit()


def load_run_info(con: sqlite3.Connection, run_id: str) -> dict:
    row = con.execute("SELECT info_json FROM run_info WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise SystemExit(f"No offline run called {run_id!r} in this database. Run `routebench evaluate` first.")
    return json.loads(row[0])


def save_ab_result(con: sqlite3.Connection, experiment: str, result: dict) -> None:
    con.execute("INSERT OR REPLACE INTO ab_results VALUES (?,?,?)",
                (experiment, datetime.now(timezone.utc).isoformat(timespec="seconds"), json.dumps(result)))
    con.commit()


def load_ab_results(con: sqlite3.Connection) -> dict[str, dict]:
    return {e: json.loads(r) for e, r in con.execute("SELECT experiment, result_json FROM ab_results ORDER BY experiment")}
