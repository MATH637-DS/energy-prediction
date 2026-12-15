import json
from datetime import UTC, datetime

from energy_prediction.status import build_status

NOW = datetime(2026, 12, 15, 12, 8, tzinfo=UTC)


def write_lines(path, records) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def accepted(origin: str, logged_at: str, **extra) -> dict:
    return {
        "logged_at": logged_at,
        "origin_time": origin,
        "outcome": "accepted",
        "model_version": "ridge-test",
        "sources": {"classroom_6h": "model"},
        "errors": [],
        **extra,
    }


def test_status_summarizes_logs_and_flags_problems(tmp_path) -> None:
    log = tmp_path / "submission_log.jsonl"
    write_lines(
        log,
        [
            accepted("2026-12-14T10:00:00Z", "2026-12-14T09:51:10Z"),
            {
                "logged_at": "2026-12-15T09:51:10Z",
                "dry_run": True,
                "outcome": "dry_run",
            },
            {
                "logged_at": "2026-12-15T10:51:40Z",
                "origin_time": "2026-12-15T11:00:00Z",
                "outcome": "failed",
                "http_status": None,
                "errors": ["network error"],
            },
            accepted(
                "2026-12-15T12:00:00Z",
                "2026-12-15T11:51:20Z",
                errors=["429 rate limited"],
                sources={"classroom_6h": "fallback_week_lag"},
            ),
        ],
    )
    with log.open("a") as f:
        f.write("not json\n")
    state = tmp_path / "collection_state.json"
    state.write_text(
        json.dumps({"cursor": 42, "last_forecast_as_of": "2026-12-15T12:00:00Z"})
    )
    obs = tmp_path / "observations.jsonl"
    write_lines(
        obs,
        [
            {"timestamp": "2026-12-15T11:45:00.000Z"},
            {"timestamp": "2026-12-15T12:00:00.000Z"},
        ],
    )

    status = build_status(log, state, obs, now=NOW, units={})

    assert status["collection"] == {
        "latest_reading": "2026-12-15T12:00:00.000Z",
        "cursor": 42,
        "latest_weather_forecast": "2026-12-15T12:00:00Z",
    }
    subs = status["submissions"]
    assert subs["latest_accepted_round"] == "2026-12-15T12:00:00Z"
    assert (subs["accepted"], subs["failed"], subs["problems_last_24h"]) == (2, 1, 2)
    failed, retried = status["recent_problems"]
    assert failed["outcome"] == "failed" and failed["errors"] == ["network error"]
    assert retried["backups"] == {"classroom_6h": "fallback_week_lag"}
    json.dumps(status, allow_nan=False)


def test_status_with_no_files_yet(tmp_path) -> None:
    status = build_status(
        tmp_path / "log", tmp_path / "state", tmp_path / "obs", now=NOW, units={}
    )
    assert status["collection"]["latest_reading"] is None
    assert status["submissions"]["accepted"] == 0
    assert status["recent_problems"] == []
