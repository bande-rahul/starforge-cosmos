from datetime import datetime, timedelta, timezone
from src.database import calculate_72h_sleep_debt, init_db, insert_sleep_session


def test_72h_sleep_debt_and_deduplication(tmp_path):
    db_file = tmp_path / "test_cosmos.db"
    init_db(db_file)
    now = datetime(2026, 6, 10, 12, 0, 0, tzinfo=timezone.utc)

    # Insert 3 days of 6h sleep @ 0.85 efficiency = 5.1h effective/day -> 15.3h total -> 24 - 15.3 = 8.7h debt
    for d in range(1, 4):
        end_dt = now - timedelta(days=d - 1, hours=4)
        start_dt = end_dt - timedelta(hours=6)
        res1 = insert_sleep_session(
            "AST-01", start_dt.isoformat(), end_dt.isoformat(), 6.0, 0.85, d, db_path=db_file
        )
        assert res1["inserted"] is True
        # Duplicate packet should be ignored
        res2 = insert_sleep_session(
            "AST-01", start_dt.isoformat(), end_dt.isoformat(), 6.0, 0.85, d, db_path=db_file
        )
        assert res2["duplicate"] is True

    debt_info = calculate_72h_sleep_debt("AST-01", forecast_timestamp_utc=now, db_path=db_file)
    assert debt_info["sessions_found"] == 3
    assert debt_info["data_completeness_pct"] == 100.0
    assert debt_info["sleep_debt_72h"] == 8.7

    # Separate astronaut should have 0 sessions
    other_info = calculate_72h_sleep_debt("AST-02", forecast_timestamp_utc=now, db_path=db_file)
    assert other_info["sessions_found"] == 0
    assert other_info["is_estimated"] is True
