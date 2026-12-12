import pytest
from src.scheduler import auto_reschedule_tasks


def _make_curve(values):
    return [{"hour_offset": i, "hour_label": f"+{i}h", "readiness": v} for i, v in enumerate(values)]


def test_duplicate_slot_and_deferred():
    curve = _make_curve([50.0] * 12)
    curve[5]["readiness"] = 80.0
    schedule = [
        {"task_name": "EVA-1", "hour_offset": 5, "workload": "HIGH"},
        {"task_name": "EVA-2", "hour_offset": 5, "workload": "HIGH"},
    ]
    conflicts, timeline = auto_reschedule_tasks(curve, schedule)
    assert timeline[0]["action"] == "CLEARED"
    assert timeline[1]["action"] == "DEFERRED"
    assert "DEFERRED" in timeline[1]["reason"]
    assert len(conflicts) == 1


def test_invalid_hour_raises():
    curve = _make_curve([80.0] * 12)
    with pytest.raises(ValueError, match="Invalid hour_offset"):
        auto_reschedule_tasks(curve, [{"task_name": "Bad", "hour_offset": 15, "workload": "LOW"}])


def test_empty_schedule():
    conflicts, timeline = auto_reschedule_tasks(_make_curve([80.0] * 12), [])
    assert conflicts == []
    assert timeline == []
