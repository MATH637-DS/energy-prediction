"""Summarize collection and submission health for the dashboard.

Built from files the server already keeps: the collection state, the
submission log and the last result of each systemd timer job. The curve job
publishes it to docs/data/server-status.json in the same hourly commit.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from energy_prediction.collection.demand import OBS_FILE, STATE_FILE
from energy_prediction.submission.submit import LOG_FILE, iso

UNITS = ("energy-collect", "energy-submit", "energy-curve")
RECENT_PROBLEMS = 10


def unit_status(unit: str) -> dict[str, str | None]:
    """Last run time and result of a systemd service, or None if unavailable."""
    try:
        out = subprocess.run(
            [
                "systemctl",
                "show",
                f"{unit}.service",
                "--timestamp=utc",
                "-p",
                "Result",
                "-p",
                "ExecMainStartTimestamp",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {"last_run": None, "result": None}
    props = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    return {
        "last_run": props.get("ExecMainStartTimestamp") or None,
        "result": props.get("Result") or None,
    }


def latest_reading(path: Path) -> str | None:
    """Timestamp of the last line in observations.jsonl, without reading it all."""
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - 4096))
        lines = f.read().splitlines()
    try:
        return json.loads(lines[-1])["timestamp"]
    except (IndexError, ValueError, KeyError):
        return None


def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [e for e in entries if not e.get("dry_run")]


def is_problem(entry: dict[str, Any]) -> bool:
    """A failed or crashed run, or an accepted one that needed retries or backups."""
    if entry.get("outcome") in ("failed", "error"):
        return True
    sources = entry.get("sources") or {}
    used_backup = any(v != "model" for v in sources.values() if isinstance(v, str))
    return bool(entry.get("errors")) or used_backup


def summarize(entry: dict[str, Any]) -> dict[str, Any]:
    """The parts of a log entry worth showing on the dashboard."""
    fields = ("logged_at", "origin_time", "outcome", "http_status", "errors", "error")
    summary = {k: entry[k] for k in fields if k in entry}
    sources = entry.get("sources") or {}
    summary["backups"] = {k: v for k, v in sources.items() if v != "model"}
    return summary


def build_status(
    log_file: Path = LOG_FILE,
    state_file: Path = STATE_FILE,
    obs_file: Path = OBS_FILE,
    now: datetime | None = None,
    units: dict[str, dict[str, str | None]] | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    entries = read_log(log_file)
    accepted = [e for e in entries if e.get("outcome") == "accepted"]
    problems = [e for e in entries if is_problem(e)]
    recent = [
        e
        for e in problems
        if datetime.fromisoformat(e["logged_at"]) >= now - timedelta(days=1)
    ]
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    last = accepted[-1] if accepted else {}
    return {
        "generated_at": iso(now),
        "collection": {
            "latest_reading": latest_reading(obs_file),
            "cursor": state.get("cursor"),
            "latest_weather_forecast": state.get("last_forecast_as_of"),
        },
        "submissions": {
            "latest_accepted_round": last.get("origin_time"),
            "latest_model_version": last.get("model_version"),
            "accepted": len(accepted),
            "failed": sum(e.get("outcome") in ("failed", "error") for e in entries),
            "skipped": sum(e.get("outcome") == "skipped" for e in entries),
            "problems_last_24h": len(recent),
        },
        "jobs": units if units is not None else {u: unit_status(u) for u in UNITS},
        "recent_problems": [summarize(e) for e in problems[-RECENT_PROBLEMS:]],
    }
