"""Export job health and the complete saved collection and submission error
history. The curve job publishes this to docs/data/server-status.json hourly.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from energy_prediction.collection.demand import ERROR_FILE, OBS_FILE, STATE_FILE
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
            entry = json.loads(line)
            if (
                not isinstance(entry, dict)
                or entry.get("dry_run")
                or entry.get("outcome") == "dry_run"
            ):
                continue
            if datetime.fromisoformat(entry["logged_at"]).tzinfo is None:
                continue
            entries.append(entry)
        except (ValueError, KeyError, TypeError):
            continue
    return entries


def is_problem(entry: dict[str, Any]) -> bool:
    """A failed or crashed run, or an accepted one that needed retries or backups."""
    if entry.get("outcome") in ("failed", "error"):
        return True
    sources = entry.get("sources") or {}
    used_backup = any(v != "model" for v in sources.values() if isinstance(v, str))
    return bool(entry.get("errors") or entry.get("error")) or used_backup


def public_error(message: str) -> str:
    """Keep error categories without publishing raw API bodies or credentials."""
    if message.startswith("network error"):
        return "network error"
    if message in {
        "429 rate limited",
        "stopped retrying: deadline too close",
        "Missing API configuration",
        "/v1/buildings",
        "/v1/observations",
        "/v1/weather/forecast",
    }:
        return message
    if match := re.match(r"^([45]\d\d):", message):
        return f"HTTP {match[1]}"
    if match := re.match(r"^([A-Za-z]+(?:Error|Timeout|Exception))(?:\(|$)", message):
        return match[1]
    return "Job error"


def summarize(entry: dict[str, Any]) -> dict[str, Any]:
    """The parts of a log entry worth showing on the dashboard."""
    fields = ("logged_at", "origin_time", "outcome", "http_status")
    summary = {k: entry[k] for k in fields if k in entry}
    if entry.get("error"):
        summary["error"] = public_error(str(entry["error"]))
    if entry.get("errors"):
        summary["errors"] = [public_error(str(value)) for value in entry["errors"]]
    sources = entry.get("sources") or {}
    summary["backups"] = {k: v for k, v in sources.items() if v != "model"}
    return summary


def build_status(
    log_file: Path = LOG_FILE,
    state_file: Path = STATE_FILE,
    obs_file: Path = OBS_FILE,
    now: datetime | None = None,
    units: dict[str, dict[str, str | None]] | None = None,
    collection_error_file: Path = ERROR_FILE,
) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    entries = read_log(log_file)
    accepted = [e for e in entries if e.get("outcome") == "accepted"]

    def recent(entry: dict[str, Any]) -> bool:
        return (
            now - timedelta(days=1) <= datetime.fromisoformat(entry["logged_at"]) <= now
        )

    # Retain every logged failure and recovered retry. Using a backup alone
    # does not mean that the API failed to accept the submission.
    submissions = [summarize(entry) for entry in entries if is_problem(entry)]
    collection = [summarize(entry) for entry in read_log(collection_error_file)]
    collection_errors = [entry for entry in collection if recent(entry)]
    history = [
        {"job": "Collection", "outcome": "failed", **entry} for entry in collection
    ]
    history.extend(
        {"job": "Submission", **entry}
        for entry in submissions
        if entry.get("outcome") in ("failed", "error")
        or entry.get("error")
        or entry.get("errors")
    )
    history.sort(
        key=lambda entry: datetime.fromisoformat(entry["logged_at"]), reverse=True
    )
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
            "problems_last_24h": sum(recent(entry) for entry in submissions),
            "backups_last_24h": sum(
                recent(entry) and bool(entry["backups"]) for entry in submissions
            ),
        },
        "jobs": units if units is not None else {u: unit_status(u) for u in UNITS},
        "collection_errors_last_24h": len(collection_errors),
        "collection_errors": collection_errors[-RECENT_PROBLEMS:],
        "recent_problems": submissions[-RECENT_PROBLEMS:],
        "error_history": history,
    }
