from typing import Any, Dict, List


def threshold_for_workload(workload: str) -> float:
    w = workload.strip().lower()
    if w == "high":
        return 72.0
    if w == "moderate":
        return 58.0
    return 40.0


def auto_reschedule_tasks(
    curve: List[Dict[str, Any]], schedule: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    conflicts: List[Dict[str, Any]] = []
    timeline: List[Dict[str, Any]] = []
    occupied_hours: set[int] = set()
    sorted_best = sorted(curve, key=lambda x: x["readiness"], reverse=True)

    for task in schedule:
        hour_offset = int(task["hour_offset"])
        task_name = str(task["task_name"])
        workload = str(task["workload"])

        orig_slot = next((c for c in curve if c["hour_offset"] == hour_offset), curve[0])
        req_threshold = threshold_for_workload(workload)

        if orig_slot["readiness"] < req_threshold:
            conflicts.append(
                {
                    "task_name": task_name,
                    "workload": workload.upper(),
                    "original_hour": orig_slot["hour_label"],
                    "readiness_at_slot": orig_slot["readiness"],
                    "required_threshold": req_threshold,
                }
            )

            best_slot = next(
                (
                    s for s in sorted_best
                    if s["hour_offset"] not in occupied_hours
                    and s["readiness"] >= req_threshold
                ),
                None,
            )

            if best_slot is not None:
                occupied_hours.add(int(best_slot["hour_offset"]))
                timeline.append(
                    {
                        "task_name": task_name,
                        "workload": workload.upper(),
                        "from_hour": orig_slot["hour_label"],
                        "to_hour": best_slot["hour_label"],
                        "new_hour_offset": int(best_slot["hour_offset"]),
                        "new_readiness": best_slot["readiness"],
                        "gain": round(float(best_slot["readiness"]) - float(orig_slot["readiness"]), 1),
                        "action": "AUTO-RESCHEDULED",
                    }
                )
            else:
                timeline.append(
                    {
                        "task_name": task_name,
                        "workload": workload.upper(),
                        "from_hour": orig_slot["hour_label"],
                        "to_hour": orig_slot["hour_label"],
                        "new_hour_offset": hour_offset,
                        "new_readiness": orig_slot["readiness"],
                        "gain": 0.0,
                        "action": "DEFERRED",
                    }
                )
        else:
            occupied_hours.add(hour_offset)
            timeline.append(
                {
                    "task_name": task_name,
                    "workload": workload.upper(),
                    "from_hour": orig_slot["hour_label"],
                    "to_hour": orig_slot["hour_label"],
                    "new_hour_offset": hour_offset,
                    "new_readiness": orig_slot["readiness"],
                    "gain": 0.0,
                    "action": "CLEARED",
                }
            )

    return conflicts, timeline