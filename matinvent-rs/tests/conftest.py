"""Collects per-family agreement statistics from test_consistency.py.

Set ``MATINVENT_RS_REPORT=/path/report.json`` to write them out at the end of
the session (used to fill the tables in docs/ARCHITECTURE.md).
"""
import json
import os

STATS: dict = {}


def record(family: str, **kv) -> None:
    STATS.setdefault(family, {}).update(kv)


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("MATINVENT_RS_REPORT")
    if path and STATS:
        with open(path, "w") as f:
            json.dump(STATS, f, indent=2, sort_keys=True, default=float)
