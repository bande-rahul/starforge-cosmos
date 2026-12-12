"""
COSMOS (AstroSleep) Deterministic Task Scheduler.
NOTE: Workload readiness thresholds (72% High, 58% Moderate, 40% Low) are
configurable prototype thresholds, not flight-certified safety limits.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_THRESHOLDS = {
    "high": 72.0,
    "moderate": 58.0,
    "low": 40.0,
}


def threshold_for_workload(workload: str, custom_thresholds: Optional[Dict[str, float]] = None) -> float:
    thresholds = custom_thresholds or DEFAULT_THRESHOLDS
    w = workload.strip().lower()
    if w in thresholds:
        return float(thresholds[w])
    return float(thresholds.get("low", 40.0))


def _slots_for_task(start_hour: int, duration_minutes: int) -> List[int]:
    n_slots = max(1, int(math.ceil(duration_minutes / 60.0)))
    return [start_hour + i for i in range(n_slots)]


def _is_window_available(
    slots: List[int],
    occupied_hours: Set[int],
    curve_by_hour: Dict[int, Dict[str, Any]],
    req_threshold: float,
    earliest_hour: int,
    allowed_windows: Optional[List[int]],
) -> bool:
    for h in slots:
        if h < 0 or h > 11 or h < earliest_hour:
            return False
        if h in occupied_hours:
            return False
        if allowed_windows is not None and h not in allowed_windows:
            return False
        slot = curve_by_hour.get(h)
        if slot is None or float(slot["readiness"]) < req_threshold:
            return False
    return True


def auto_reschedule_tasks(
    curve: List[Dict[str, Any]],
    schedule: List[Dict[str, Any]],
    custom_thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not curve or not schedule:
        return [], []

    curve_by_hour: Dict[int, Dict[str, Any]] = {int(c["hour_offset"]): c for c in curve}
    occupied_hours: Set[int] = set()
    sorted_best = sorted(curve, key=lambda x: float(x["readiness"]), reverse=True)

    timeline_slots: List[Optional[Dict[str, Any]]] = [None] * len(schedule)
    pending_conflicts: List[Tuple[int, Dict[str, Any], Dict[str, Any], float, int]] = []

    # Validate all tasks first
    for task in schedule:
        hr = int(task["hour_offset"])
        if hr < 0 or hr > 11:
            raise ValueError(f"Invalid hour_offset={hr} for task {task.get('task_name')}. Must be between 0 and 11.")

    # Pass 1: Lock all CLEARED non-overlapping tasks first
    for idx, task in enumerate(schedule):
        hour_offset = int(task["hour_offset"])
        task_name = str(task.get("task_name") or task.get("name") or f"Task-{idx+1}")
        workload = str(task.get("workload", "MODERATE"))
        duration_min = int(task.get("duration_minutes", int(task.get("duration_hours", 1)) * 60))
        slots = _slots_for_task(hour_offset, duration_min)
        req_threshold = threshold_for_workload(workload, custom_thresholds)
        orig_slot = curve_by_hour.get(hour_offset, curve[0])
        orig_readiness = float(orig_slot["readiness"])
        is_fixed = bool(task.get("fixed", False))

        slot_free = all(0 <= s <= 11 and s not in occupied_hours for s in slots)
        all_slots_ready = all(
            s in curve_by_hour and float(curve_by_hour[s]["readiness"]) >= req_threshold
            for s in slots
        )

        if slot_free and all_slots_ready:
            occupied_hours.update(slots)
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "original_time": orig_slot["hour_label"],
                "suggested_time": orig_slot["hour_label"],
                "from_hour": orig_slot["hour_label"],
                "to_hour": orig_slot["hour_label"],
                "new_hour_offset": hour_offset,
                "original_readiness": orig_readiness,
                "new_readiness": orig_readiness,
                "required_threshold": req_threshold,
                "readiness_improvement": 0.0,
                "gain": 0.0,
                "reason": "Readiness meets threshold and slot is available.",
                "action": "CLEARED",
                "status": "CLEARED",
            }
        elif is_fixed:
            occupied_hours.update(s for s in slots if 0 <= s <= 11)
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "original_time": orig_slot["hour_label"],
                "suggested_time": orig_slot["hour_label"],
                "from_hour": orig_slot["hour_label"],
                "to_hour": orig_slot["hour_label"],
                "new_hour_offset": hour_offset,
                "original_readiness": orig_readiness,
                "new_readiness": orig_readiness,
                "required_threshold": req_threshold,
                "readiness_improvement": 0.0,
                "gain": 0.0,
                "reason": "Fixed task below readiness threshold; requires human review.",
                "action": "REQUIRES REVIEW",
                "status": "REQUIRES REVIEW",
            }
        else:
            priority = int(task.get("priority", 1))
            pending_conflicts.append((idx, task, orig_slot, req_threshold, priority))

    # Pass 2: Reschedule highest-priority and highest-threshold conflicts first
    pending_conflicts.sort(key=lambda item: (item[4], item[3]), reverse=True)

    for idx, task, orig_slot, req_threshold, _ in pending_conflicts:
        hour_offset = int(task["hour_offset"])
        task_name = str(task.get("task_name") or task.get("name") or f"Task-{idx+1}")
        workload = str(task.get("workload", "MODERATE"))
        duration_min = int(task.get("duration_minutes", int(task.get("duration_hours", 1)) * 60))
        earliest_hour = int(task.get("earliest_hour", 0))
        allowed_windows = task.get("allowed_windows")
        orig_readiness = float(orig_slot["readiness"])

        best_slot = None
        for cand in sorted_best:
            cand_hr = int(cand["hour_offset"])
            cand_slots = _slots_for_task(cand_hr, duration_min)
            if _is_window_available(
                cand_slots, occupied_hours, curve_by_hour, req_threshold, earliest_hour, allowed_windows
            ):
                best_slot = cand
                break

        if best_slot is not None:
            new_hour = int(best_slot["hour_offset"])
            new_slots = _slots_for_task(new_hour, duration_min)
            occupied_hours.update(new_slots)
            new_readiness = float(best_slot["readiness"])
            gain = round(new_readiness - orig_readiness, 1)
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "original_time": orig_slot["hour_label"],
                "suggested_time": best_slot["hour_label"],
                "from_hour": orig_slot["hour_label"],
                "to_hour": best_slot["hour_label"],
                "new_hour_offset": new_hour,
                "original_readiness": orig_readiness,
                "new_readiness": new_readiness,
                "required_threshold": req_threshold,
                "readiness_improvement": gain,
                "gain": gain,
                "reason": f"Moved to {best_slot['hour_label']} to meet {req_threshold}% readiness threshold.",
                "action": "AUTO-RESCHEDULED",
                "status": "AUTO-RESCHEDULED",
            }
        else:
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "original_time": orig_slot["hour_label"],
                "suggested_time": orig_slot["hour_label"],
                "from_hour": orig_slot["hour_label"],
                "to_hour": orig_slot["hour_label"],
                "new_hour_offset": hour_offset,
                "original_readiness": orig_readiness,
                "new_readiness": orig_readiness,
                "required_threshold": req_threshold,
                "readiness_improvement": 0.0,
                "gain": 0.0,
                "reason": "DEFERRED — No suitable execution window available.",
                "action": "DEFERRED",
                "status": "DEFERRED",
            }

    timeline = [entry for entry in timeline_slots if entry is not None]
    # Recalculate unresolved conflicts after optimization
    remaining_conflicts = [
        {
            "task_name": entry["task_name"],
            "workload": entry["workload"],
            "original_hour": entry["original_time"],
            "readiness_at_slot": entry["new_readiness"],
            "required_threshold": entry["required_threshold"],
            "status": entry["status"],
        }
        for entry in timeline
        if entry["status"] in ("DEFERRED", "REQUIRES REVIEW")
    ]
    return remaining_conflicts, timeline
