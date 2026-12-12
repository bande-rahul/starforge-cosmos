import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "astrosleep.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wearable_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                device_source TEXT NOT NULL,
                astronaut_id TEXT NOT NULL,
                hr_bpm REAL NOT NULL,
                hrv_rmssd REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                sleep_efficiency REAL NOT NULL,
                spo2 REAL DEFAULT 98.0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mission_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                fatigue_class TEXT NOT NULL,
                current_readiness REAL NOT NULL,
                conflicts_count INTEGER NOT NULL,
                rescheduled_json TEXT NOT NULL,
                countermeasures_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_wearable_packet(packet: Dict[str, Any]) -> Dict[str, Any]:
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO wearable_telemetry
            (timestamp_utc, device_source, astronaut_id, hr_bpm, hrv_rmssd, sleep_hours, sleep_efficiency, spo2)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                packet.get("device_source", "Wearable BLE / HealthKit"),
                packet.get("astronaut_id", "CDR-01"),
                float(packet["hr_bpm"]),
                float(packet["hrv_rmssd"]),
                float(packet["sleep_hours"]),
                float(packet.get("sleep_efficiency", 0.85)),
                float(packet.get("spo2", 98.0)),
            ),
        )
        conn.commit()
        row_id = cur.lastrowid
    return {"id": row_id, "timestamp_utc": ts, **packet}


def get_latest_wearable() -> Dict[str, Any] | None:
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM wearable_telemetry ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def log_mission_run(
    fatigue_class: str,
    current_readiness: float,
    conflicts_count: int,
    rescheduled: List[Dict[str, Any]],
    countermeasures: List[str],
) -> int:
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO mission_runs
            (timestamp_utc, fatigue_class, current_readiness, conflicts_count, rescheduled_json, countermeasures_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                fatigue_class,
                float(current_readiness),
                int(conflicts_count),
                json.dumps(rescheduled),
                json.dumps(countermeasures),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_recent_history(limit: int = 10) -> Dict[str, Any]:
    init_db()
    with get_conn() as conn:
        wearables = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM wearable_telemetry ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        ]
        runs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM mission_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        ]
    return {"wearable_logs": wearables, "mission_runs": runs}