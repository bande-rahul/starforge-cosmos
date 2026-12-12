"""
COSMOS (AstroSleep) SQLite Persistence & 72-Hour Historical Sleep Debt Engine.
NOTE: SQLite is used for local/prototype persistence; ephemeral filesystems on
cloud hosts (e.g., Render free tier) do not persist SQLite across restarts.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "astrosleep.db"


def get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    with get_conn(db_path) as conn:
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
            CREATE TABLE IF NOT EXISTS sleep_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                astronaut_id TEXT NOT NULL,
                sleep_start_utc TEXT NOT NULL,
                sleep_end_utc TEXT NOT NULL,
                sleep_duration_hrs REAL NOT NULL,
                sleep_efficiency REAL NOT NULL,
                mission_day INTEGER NOT NULL,
                record_source TEXT NOT NULL,
                is_simulation INTEGER NOT NULL DEFAULT 0,
                created_at_utc TEXT NOT NULL,
                UNIQUE(astronaut_id, sleep_start_utc, sleep_end_utc)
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


def check_db_health(db_path: Optional[Path] = None) -> bool:
    try:
        with get_conn(db_path) as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except Exception:
        return False


def insert_wearable_packet(packet: Dict[str, Any], db_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with get_conn(db_path) as conn:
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


def insert_sleep_session(
    astronaut_id: str,
    sleep_start_utc: str,
    sleep_end_utc: str,
    sleep_duration_hrs: float,
    sleep_efficiency: float = 0.85,
    mission_day: int = 1,
    record_source: str = "wearable_telemetry",
    is_simulation: bool = False,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inserts a sleep session, deduplicating on (astronaut_id, sleep_start_utc, sleep_end_utc)."""
    init_db(db_path)
    now_ts = datetime.now(timezone.utc).isoformat()
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO sleep_history
            (astronaut_id, sleep_start_utc, sleep_end_utc, sleep_duration_hrs,
             sleep_efficiency, mission_day, record_source, is_simulation, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                astronaut_id,
                sleep_start_utc,
                sleep_end_utc,
                float(sleep_duration_hrs),
                float(sleep_efficiency),
                int(mission_day),
                record_source,
                1 if is_simulation else 0,
                now_ts,
            ),
        )
        conn.commit()
        inserted = cur.rowcount > 0
    return {
        "inserted": inserted,
        "duplicate": not inserted,
        "astronaut_id": astronaut_id,
        "sleep_start_utc": sleep_start_utc,
        "sleep_end_utc": sleep_end_utc,
    }


def calculate_72h_sleep_debt(
    astronaut_id: str,
    forecast_timestamp_utc: Optional[datetime] = None,
    sleep_requirement_hrs: float = 8.0,
    include_simulations: bool = False,
    fallback_daily_sleep_hrs: Optional[float] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Calculates real 72-hour accumulated sleep debt from SQLite history for a specific astronaut.
    Only uses sessions ending at or before forecast_timestamp_utc.
    """
    init_db(db_path)
    ref_dt = forecast_timestamp_utc or datetime.now(timezone.utc)
    window_start = ref_dt - timedelta(hours=72)

    query = """
        SELECT sleep_start_utc, sleep_end_utc, sleep_duration_hrs, sleep_efficiency
        FROM sleep_history
        WHERE astronaut_id = ?
          AND sleep_end_utc <= ?
          AND sleep_end_utc >= ?
    """
    params: List[Any] = [astronaut_id, ref_dt.isoformat(), window_start.isoformat()]
    if not include_simulations:
        query += " AND is_simulation = 0"

    with get_conn(db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    if not rows:
        est_sleep = fallback_daily_sleep_hrs if fallback_daily_sleep_hrs is not None else sleep_requirement_hrs
        est_debt = round(max(0.0, (sleep_requirement_hrs - est_sleep) * 3.0), 2)
        return {
            "astronaut_id": astronaut_id,
            "sleep_debt_72h": est_debt,
            "sessions_found": 0,
            "data_completeness_pct": 0.0,
            "is_estimated": True,
            "note": "Insufficient historical sleep records; using estimated 72h debt.",
        }

    total_effective_sleep = 0.0
    for r in rows:
        dur = float(r["sleep_duration_hrs"])
        eff = float(r["sleep_efficiency"])
        total_effective_sleep += dur * eff

    expected_72h = sleep_requirement_hrs * 3.0
    debt_72h = round(max(0.0, expected_72h - total_effective_sleep), 2)
    completeness = round(min(100.0, (len(rows) / 3.0) * 100.0), 1)

    return {
        "astronaut_id": astronaut_id,
        "sleep_debt_72h": debt_72h,
        "sessions_found": len(rows),
        "data_completeness_pct": completeness,
        "is_estimated": len(rows) < 3,
        "note": "Calculated from historical SQLite sleep records." if len(rows) >= 3 else f"Partial history ({len(rows)}/3 days).",
    }


def get_latest_wearable(db_path: Optional[Path] = None) -> Dict[str, Any] | None:
    init_db(db_path)
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM wearable_telemetry ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def log_mission_run(
    fatigue_class: str,
    current_readiness: float,
    conflicts_count: int,
    rescheduled: List[Dict[str, Any]],
    countermeasures: Any,
    db_path: Optional[Path] = None,
) -> int:
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with get_conn(db_path) as conn:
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


def get_recent_history(limit: int = 10, db_path: Optional[Path] = None) -> Dict[str, Any]:
    init_db(db_path)
    with get_conn(db_path) as conn:
        wearable_rows = conn.execute(
            "SELECT * FROM wearable_telemetry ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        run_rows = conn.execute(
            "SELECT * FROM mission_runs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return {
        "wearable_logs": [dict(r) for r in wearable_rows],
        "mission_runs": [dict(r) for r in run_rows],
    }
