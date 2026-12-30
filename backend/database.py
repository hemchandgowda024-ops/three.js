"""Local SQLite persistence for JalRakshak AI sample analysis history and printable reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "jalrakshak_history.db"


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the local SQLite history table if missing."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sample_history (
                sample_uid TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                source_tag TEXT NOT NULL,
                predicted_potable INTEGER,
                potable_probability REAL,
                predicted_ph REAL,
                anomaly_score REAL,
                is_anomaly INTEGER,
                cluster_id INTEGER,
                priority_level TEXT,
                model_version TEXT,
                inputs_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(sample_uid: str, source_tag: str, result: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, Any]:
    """Persist one completed analysis payload and return its compact summary record."""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clf = result.get("classification") or {}
    reg = result.get("regression") or {}
    anom = result.get("anomaly") or {}
    clust = result.get("clustering") or {}
    prio = result.get("laboratory_priority") or {}
    model_version = result.get("model_version", "1.1.0-bciml503")

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO sample_history (
                sample_uid, created_at_utc, source_tag,
                predicted_potable, potable_probability, predicted_ph,
                anomaly_score, is_anomaly, cluster_id, priority_level,
                model_version, inputs_json, result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample_uid,
                created_at,
                source_tag,
                clf.get("predicted_label"),
                clf.get("potable_probability"),
                reg.get("predicted_value"),
                anom.get("decision_score"),
                1 if anom.get("is_anomaly") else 0 if anom.get("is_anomaly") is False else None,
                clust.get("cluster_id"),
                prio.get("level"),
                model_version,
                json.dumps(result.get("cleaned_input", {})),
                json.dumps(result),
            ),
        )
        conn.commit()

    return {
        "sample_uid": sample_uid,
        "created_at_utc": created_at,
        "source_tag": source_tag,
        "predicted_potable": clf.get("predicted_label"),
        "potable_probability": clf.get("potable_probability"),
        "predicted_ph": reg.get("predicted_value"),
        "anomaly_score": anom.get("decision_score"),
        "is_anomaly": anom.get("is_anomaly"),
        "cluster_id": clust.get("cluster_id"),
        "priority_level": prio.get("level"),
        "model_version": model_version,
    }


def list_history(limit: int = 50, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return recent saved sample analysis records (local analysis timestamps, not sensor logs)."""
    if not db_path.exists():
        return []
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT sample_uid, created_at_utc, source_tag, predicted_potable,
                   potable_probability, predicted_ph, anomaly_score, is_anomaly,
                   cluster_id, priority_level, model_version
            FROM sample_history
            ORDER BY created_at_utc DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_history_item(sample_uid: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Retrieve full stored analysis report JSON by sample_uid."""
    if not db_path.exists():
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT sample_uid, created_at_utc, source_tag, result_json FROM sample_history WHERE sample_uid = ?",
            (sample_uid,),
        ).fetchone()
    if row is None:
        return None
    payload = json.loads(row["result_json"])
    payload["sample_uid"] = row["sample_uid"]
    payload["created_at_utc"] = row["created_at_utc"]
    payload["source_tag"] = row["source_tag"]
    return payload


def delete_history_item(sample_uid: str, db_path: Path = DB_PATH) -> bool:
    """Delete one stored analysis record by sample_uid."""
    if not db_path.exists():
        return False
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM sample_history WHERE sample_uid = ?", (sample_uid,))
        conn.commit()
        return cur.rowcount > 0
