"""Use unchanged grasp diagnostics to select complete trajectory candidates."""


def incomplete(summary):
    return any(summary[k] < summary["moving"] for k in ("near", "pair", "static"))


def retry_evidence(report, summary):
    arm = report["pelvis_pivot"]["history"][0]
    return incomplete(summary) and arm["arm_only"] and arm["peak_m"] > .002


def score(item):
    s = item["summary"]
    return (item["clear"], item.get("supported_pairs", min(s["pair"], s["static"])),
            s["pair"], s["static"], s["near"], -s["p95_drift_mm"], -item.get("jerk", 0.))
