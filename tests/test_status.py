import json
from datetime import UTC, datetime

import httpx
import pytest

from energy_prediction.collection import demand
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
        tmp_path / "log",
        tmp_path / "state",
        tmp_path / "obs",
        now=NOW,
        units={},
        collection_error_file=tmp_path / "collection",
    )
    assert status["collection"]["latest_reading"] is None
    assert status["submissions"]["accepted"] == 0
    assert status["recent_problems"] == []
    assert status["error_history"] == []


def test_history_includes_old_failures_and_recoveries_without_exposing_private_logs(
    tmp_path,
):
    log, collection = tmp_path / "log", tmp_path / "collection"
    write_lines(
        collection,
        [
            {"logged_at": "2026-12-01T09:00:00Z", "error": "ReadTimeout"},
            {
                "logged_at": "2026-12-14T12:08:00Z",
                "http_status": 503,
                "error": "/v1/observations",
            },
        ],
    )
    write_lines(
        log,
        [
            *[
                {
                    "logged_at": f"2026-12-10T{hour:02d}:00:00Z",
                    "outcome": "failed",
                    "http_status": 409,
                    "response": {"private": "raw payload"},
                }
                for hour in range(12)
            ],
            {"logged_at": "2026-12-15T08:00:00Z", "outcome": "error", "dry_run": True},
            {"logged_at": "bad timestamp", "outcome": "failed"},
            {
                "logged_at": "2026-12-15T09:00:00Z",
                "outcome": "error",
                "error": "RuntimeError('private message')",
            },
            accepted(
                "2026-12-15T11:00:00Z",
                "2026-12-15T10:51:00Z",
                errors=["503: private response", "network error: private URL"],
            ),
            accepted(
                "2026-12-15T12:00:00Z",
                "2026-12-15T11:51:00Z",
                sources={"library_6h": "fallback_week_lag"},
            ),
        ],
    )
    report = build_status(
        log,
        tmp_path / "state",
        tmp_path / "obs",
        now=NOW,
        units={},
        collection_error_file=collection,
    )
    history = report["error_history"]
    assert len(history) == 16
    assert len(report["recent_problems"]) == 10
    assert report["collection_errors_last_24h"] == 1
    assert report["submissions"]["problems_last_24h"] == 3
    assert report["submissions"]["backups_last_24h"] == 1
    assert history[0]["job"] == "Submission" and history[0]["outcome"] == "accepted"
    assert history[0]["errors"] == ["HTTP 503", "network error"]
    assert history[1]["error"] == "RuntimeError"
    assert history[2]["job"] == "Collection"
    assert history[-1]["logged_at"] == "2026-12-01T09:00:00Z"
    assert "private" not in json.dumps(report)


def test_collection_failure_survives_next_success_and_is_safe_to_publish(
    tmp_path, monkeypatch
):
    path = tmp_path / "collection_errors.jsonl"
    monkeypatch.setattr(demand, "ERROR_FILE", path)

    def fail():
        request = httpx.Request("GET", "https://api.test/v1/observations?private=value")
        httpx.Response(503, request=request).raise_for_status()

    monkeypatch.setattr(demand, "collect", fail)
    with pytest.raises(httpx.HTTPStatusError):
        demand.main()
    monkeypatch.setattr(demand, "collect", lambda: None)
    demand.main()
    assert "private" not in path.read_text()
    status = build_status(
        tmp_path / "log",
        tmp_path / "state",
        tmp_path / "obs",
        units={"energy-collect": {"result": "success"}},
        collection_error_file=path,
    )
    assert status["collection_errors_last_24h"] == 1
    assert status["collection_errors"][0]["http_status"] == 503
    assert status["collection_errors"][0]["error"] == "/v1/observations"
