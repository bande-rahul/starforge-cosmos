from typing import Any, Dict, List, Optional


def threshold_for_workload(workload: str) -> float:
    w = workload.strip().lower()
    if w == "high":
        return 72.0
    if w == "moderate":
        return 58.0
    return 40.0


def find_valid_slot(
    sorted_best: List[Dict[str, Any]],
    occupied_hours: set[int],
    req_threshold: float,
) -> Optional[Dict[str, Any]]:
    """Return the highest-readiness unoccupied slot meeting req_threshold, or None."""
    return next(
        (
            s
            for s in sorted_best
            if int(s["hour_offset"]) not in occupied_hours
            and float(s["readiness"]) >= req_threshold
        ),
        None,
    )


def auto_reschedule_tasks(
    curve: List[Dict[str, Any]], schedule: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not curve or not schedule:
        return [], []

    conflicts: List[Dict[str, Any]] = []
    occupied_hours: set[int] = set()
    sorted_best = sorted(curve, key=lambda x: float(x["readiness"]), reverse=True)

    # Hold results indexed by original schedule position to preserve order
    timeline_slots: List[Optional[Dict[str, Any]]] = [None] * len(schedule)
    pending_conflicts: List[tuple[int, Dict[str, Any], Dict[str, Any], float]] = []

    # Pass 1: Lock all CLEARED tasks first so rescheduled tasks cannot steal their slots
    for idx, task in enumerate(schedule):
        hour_offset = int(task["hour_offset"])
        task_name = str(task["task_name"])
        workload = str(task["workload"])

        orig_slot = next((c for c in curve if int(c["hour_offset"]) == hour_offset), curve[0])
        req_threshold = threshold_for_workload(workload)

        if float(orig_slot["readiness"]) >= req_threshold:
            occupied_hours.add(hour_offset)
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "from_hour": orig_slot["hour_label"],
                "to_hour": orig_slot["hour_label"],
                "new_hour_offset": hour_offset,
                "new_readiness": orig_slot["readiness"],
                "gain": 0.0,
                "action": "CLEARED",
            }
        else:
            conflicts.append(
                {
                    "task_name": task_name,
                    "workload": workload.upper(),
                    "original_hour": orig_slot["hour_label"],
                    "readiness_at_slot": orig_slot["readiness"],
                    "required_threshold": req_threshold,
                }
            )
            pending_conflicts.append((idx, task, orig_slot, req_threshold))

    # Pass 2: Reschedule highest-threshold conflicts first so HIGH tasks get peak readiness slots
    pending_conflicts.sort(key=lambda item: item[3], reverse=True)

    for idx, task, orig_slot, req_threshold in pending_conflicts:
        hour_offset = int(task["hour_offset"])
        task_name = str(task["task_name"])
        workload = str(task["workload"])

        best_slot = find_valid_slot(
            sorted_best=sorted_best,
            occupied_hours=occupied_hours,
            req_threshold=req_threshold,
        )

        if best_slot is not None:
            new_hour = int(best_slot["hour_offset"])
            occupied_hours.add(new_hour)
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "from_hour": orig_slot["hour_label"],
                "to_hour": best_slot["hour_label"],
                "new_hour_offset": new_hour,
                "new_readiness": best_slot["readiness"],
                "gain": round(float(best_slot["readiness"]) - float(orig_slot["readiness"]), 1),
                "action": "AUTO-RESCHEDULED",
            }
        else:
            timeline_slots[idx] = {
                "task_name": task_name,
                "workload": workload.upper(),
                "from_hour": orig_slot["hour_label"],
                "to_hour": orig_slot["hour_label"],
                "new_hour_offset": hour_offset,
                "new_readiness": orig_slot["readiness"],
                "gain": 0.0,
                "action": "DEFERRED",
            }

    timeline = [entry for entry in timeline_slots if entry is not None]
    return conflicts, timeline