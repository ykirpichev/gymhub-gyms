"""Bounded public summaries of validation reports. The reports themselves (verifier output, error
strings, grader details) stay on the runner; only what is printed here reaches the public log.

    python .github/scripts/check_summary.py env <check.json>        python -m gymhub.envtasks check
    python .github/scripts/check_summary.py gymkit <validate.json>  python -m gymhub.runner.validate

Each printed row has a name from a strict character set, ok/BAD, and a status (env) or check kind
(gymkit) from a fixed list; then counts. A missing, unreadable, malformed, empty or oversized report
is BAD with a fixed message, never a traceback. Exit 0 only when every check is ok.
"""

from __future__ import annotations

import json
import re
import sys

MAX_CHECKS = {"env": 200, "gymkit": 5000}  # a big gymkit gym has a few hundred checks
MAX_ROWS = 50
MAX_BYTES = 8 * 1024 * 1024
NAME = re.compile(r"[A-Za-z0-9_./-]{1,80}\Z")
STATUSES = frozenset({"passed", "failed", "verifier_error", "error", "timeout", "skipped"})
LANG = re.compile(r"[a-z0-9+_-]{1,20}\Z")


def _name(value) -> str:
    return value if isinstance(value, str) and NAME.fullmatch(value) else "?"


def _status(value, allowed) -> str:
    return value if isinstance(value, str) and value in allowed else "other"


def _load(path: str, kind: str) -> list | str:
    """The report's checks, or a fixed reason it cannot be used."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_BYTES + 1)
    except OSError:
        return "no report"
    if len(data) > MAX_BYTES:
        return "report too large"
    try:
        report = json.loads(data)
    except (ValueError, RecursionError):
        return "report is not readable JSON"
    checks = report.get("checks") if isinstance(report, dict) else None
    if not isinstance(checks, list):
        return "report has no list of checks"
    if not checks:
        return "report has no checks"
    if len(checks) > MAX_CHECKS[kind]:
        return "report has too many checks"
    if any(not isinstance(check, dict) for check in checks):
        return "report has a malformed check"
    return checks


def summarize(kind: str, path: str, out=print) -> int:
    checks = _load(path, kind)
    if isinstance(checks, str):
        out(f"BAD {checks} (details stay on the runner)")
        return 1
    rows, bad = [], 0
    for check in checks:
        status = check.get("status")
        known = isinstance(status, str) and status in STATUSES
        # env: a check counts as ok only with ok == true AND a known status; a missing or unknown status
        # is a malformed row whatever `ok` says.
        ok = check.get("ok") is True and (kind != "env" or known)
        bad += not ok
        if kind == "env":
            row = f"{_name(check.get('check'))}: {_status(check.get('status'), STATUSES)}"
        else:
            lang = check.get("lang") if isinstance(check.get("lang"), str) and LANG.fullmatch(check.get("lang")) else "?"
            row = f"{_name(check.get('slug'))} {lang}" if check.get("lang") else _name(check.get("slug"))
            row += f" {_name(check.get('what'))}"
        if kind == "env" or not ok:  # gymkit: only failures, there can be hundreds of checks
            rows.append(("ok  " if ok else "BAD ") + row)
    for row in rows[:MAX_ROWS]:
        out(row)
    if len(rows) > MAX_ROWS:
        out(f"... {len(rows) - MAX_ROWS} more rows not shown")
    out(f"{len(checks)} checks, {bad} failed")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("env", "gymkit"):
        print(__doc__, file=sys.stderr)
        return 2
    return summarize(argv[0], argv[1])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
