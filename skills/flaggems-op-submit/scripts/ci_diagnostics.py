"""Explain observed checks separately from merge conflicts and required coverage."""
import time


def diagnose(pr, required=(), now=None):
    now = time.time() if now is None else now
    latest = {}
    for c in pr.get("ci_checks", []):
        key = ("check", c.get("name"), (c.get("app") or {}).get("id"))
        if int(c.get("id", 0)) >= int(latest.get(key, {}).get("id", 0)):
            latest[key] = c
    for c in pr.get("ci_statuses", []):
        key = ("status", c.get("context"))
        if int(c.get("id", 0)) >= int(latest.get(key, {}).get("id", 0)):
            latest[key] = c
    passed = sum((c.get("status") == "completed" and c.get("conclusion") == "success")
                 if key[0] == "check" else c.get("state") == "success" for key, c in latest.items())
    names = {key[1] for key in latest}
    total = len(latest)
    two = passed == total == 2
    fresh = pr.get("sync_status") == "ok" and bool(pr.get("last_sync")) and now - pr["last_sync"] <= 600
    conflict = "unknown"
    if fresh:
        if pr.get("state") in {"merged", "closed"}:
            conflict = "not-applicable"
        elif pr.get("mergeable") is False or pr.get("mergeable_state") == "dirty":
            conflict = "confirmed"
        elif pr.get("mergeable") is True:
            conflict = "clear"
    required_missing = sorted(set(required) - names)
    if not fresh:
        action = "refresh-pr-snapshot"
    elif conflict == "confirmed":
        action = "resolve-conflicts-before-CI"
    elif pr.get("state") in {"merged", "closed"}:
        action = "historical-evidence-only"
    elif conflict == "unknown":
        action = "recheck-mergeability"
    elif two or required_missing or not required:
        action = "inspect-workflow-coverage"
    else:
        action = "verify-vendor-hardware-and-required-checks"
    return {
        "check_scope": "observed-current-head; not-the-GitHub-UI-denominator-or-vendor-coverage",
        "passed": passed, "total": total, "two_of_two_signal": two,
        "required_missing": required_missing, "required_set_known": bool(required),
        "conflict": conflict, "fresh": fresh, "next_action": action,
    }
