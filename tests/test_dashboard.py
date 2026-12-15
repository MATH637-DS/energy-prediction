"""Dashboard data export tests using a fake API."""

import json

import httpx
import pytest

from energy_prediction.dashboard import (
    export_dashboard,
    load_model_curve,
    observations_after,
)


def api_response(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/v1/status":
        return httpx.Response(
            200,
            json={
                "server_time": "2026-12-03T16:20:00Z",
                "team": {"team_id": "team-1"},
                "latest_reading": {
                    "cursor": 2,
                    "timestamp": "2026-12-03T16:00:00Z",
                },
                "forecast_round": {"deadline": "2026-12-03T17:00:00Z"},
            },
        )
    if request.url.path == "/v1/observations":
        assert request.url.params["after"] == "0"
        assert request.url.params["limit"] == "96"
        return httpx.Response(
            200,
            json={
                "next_cursor": 2,
                "has_more": False,
                "data": [
                    {
                        "cursor": 1,
                        "timestamp": "2026-12-03T15:45:00Z",
                        "quality": "live",
                        "scorable": True,
                        "demand_kw": {
                            "classroom": 140.0,
                            "residence": 130.0,
                            "laboratory": 250.0,
                            "recreation": 160.0,
                            "library": 150.0,
                        },
                    },
                    {
                        "cursor": 2,
                        "timestamp": "2026-12-03T16:00:00Z",
                        "quality": "live",
                        "scorable": True,
                        "demand_kw": {
                            "classroom": 145.0,
                            "residence": 131.0,
                            "laboratory": 251.0,
                            "recreation": 161.0,
                            "library": 151.0,
                        },
                    },
                ]
            },
        )
    if request.url.path == "/v1/submissions":
        return httpx.Response(
            200,
            json={
                "submissions": [
                    {
                        "origin_time": "2026-12-03T10:00:00Z",
                        "submitted_at": "2026-12-03T09:50:00Z",
                        "model_version": "ridge-test",
                        "predictions": [
                            {
                                "building_id": "classroom",
                                "horizon_hours": 6,
                                "demand_kw": 142.5,
                            },
                            {
                                "building_id": "classroom",
                                "horizon_hours": 24,
                                "demand_kw": 150.0,
                            },
                        ],
                    }
                ]
            },
        )
    if request.url.path == "/v1/scoreboard":
        return httpx.Response(
            200,
            json={
                "origin_from": "2026-11-26T00:00:00Z",
                "origin_to_exclusive": "2026-12-03T00:00:00Z",
                "teams": [
                    {
                        "team_id": "team-1",
                        "mae_kw": 3.2,
                        "rmse_kw": 4.1,
                        "expected_predictions": 20,
                        "submitted_predictions": 18,
                        "coverage": 0.9,
                        "by_horizon": {
                            "6": {
                                "mae_kw": 2.8,
                                "rmse_kw": 3.7,
                                "expected_predictions": 10,
                                "submitted_predictions": 9,
                                "coverage": 0.9,
                            },
                            "24": {
                                "mae_kw": 3.8,
                                "rmse_kw": 4.7,
                                "expected_predictions": 10,
                                "submitted_predictions": 9,
                                "coverage": 0.9,
                            },
                        },
                        "by_building": {
                            "classroom": {
                                "mae_kw": 3.2,
                                "rmse_kw": 4.1,
                                "expected_predictions": 5,
                                "submitted_predictions": 4,
                                "coverage": 0.8,
                            }
                        },
                    }
                ],
            },
        )
    return httpx.Response(404)


def test_export_dashboard_uses_accepted_predictions_actuals_and_scoreboard(
    tmp_path,
) -> None:
    observations_file = tmp_path / "observations.jsonl"
    observations_file.write_text(
        json.dumps(
            {
                "timestamp": "2026-12-03T15:45:00Z",
                "demand_kw": {"classroom": 140.0},
                "quality": "live",
                "scorable": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    model_curve_file = tmp_path / "model-curve.json"
    model_curve = {
        "origin": "2026-12-03T16:00:00Z",
        "generated_at": "2026-12-03T16:08:00Z",
        "model_version": "ridge-test",
        "forecasts": [
            {"building": "classroom", "horizon_hours": 1, "demand_kw": 145.0}
        ],
    }
    model_curve_file.write_text(json.dumps(model_curve), encoding="utf-8")
    transport = httpx.MockTransport(api_response)
    with httpx.Client(base_url="https://api.test", transport=transport) as client:
        dashboard = export_dashboard(
            client,
            observations_file,
            persist_observations=True,
            model_curve_file=model_curve_file,
            receipt_dir=tmp_path / "receipts",
        )

    assert dashboard["updated_at"] == "2026-12-03T16:20:00Z"
    assert "models" not in dashboard
    assert dashboard["model_curve"] == model_curve
    assert len(dashboard["historical_demand"]) == 10
    assert dashboard["system_status"]["latest_collected_reading"]["demand_kw"][
        "classroom"
    ] == 145.0
    accepted = dashboard["accepted_forecasts"]
    assert len(accepted) == 2
    assert accepted[0]["target_time"] == "2026-12-03T16:00:00Z"
    assert accepted[0]["prediction_kw"] == 142.5
    assert accepted[0]["actual_kw"] == 145.0
    assert "model_version" not in accepted[0]
    assert accepted[1]["actual_kw"] is None
    assert (
        "model_version"
        not in dashboard["system_status"]["latest_accepted_submission"]
    )

    performance = dashboard["performance"]
    assert performance["overall"]["mae_kw"] == 3.2
    assert performance["overall"]["eligible_predictions"] == 20
    assert performance["overall"]["submitted_predictions"] == 18
    assert performance["overall"]["coverage"] == 0.9
    assert performance["by_horizon"]["6"]["coverage"] == 0.9
    assert performance["by_building"]["classroom"]["coverage"] == 0.8
    persisted = [
        json.loads(line)
        for line in observations_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["cursor"] for row in persisted] == [1, 2]


def test_export_dashboard_merges_checked_in_history_with_cached_history(
    tmp_path,
) -> None:
    seed_file = tmp_path / "seed-observations.jsonl"
    seed_file.write_text(
        json.dumps(
            {
                "cursor": 1,
                "timestamp": "2026-12-03T15:45:00Z",
                "demand_kw": {"classroom": 140.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    observations_file = tmp_path / "cached-observations.jsonl"
    observations_file.write_text(
        json.dumps(
            {
                "cursor": 2,
                "timestamp": "2026-12-03T16:00:00Z",
                "demand_kw": {"classroom": 145.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    transport = httpx.MockTransport(api_response)
    with httpx.Client(base_url="https://api.test", transport=transport) as client:
        dashboard = export_dashboard(
            client,
            observations_file,
            persist_observations=True,
            seed_observations_file=seed_file,
            receipt_dir=tmp_path / "receipts",
        )

    assert [row["timestamp"] for row in dashboard["historical_demand"]] == [
        "2026-12-03T15:45:00Z",
        "2026-12-03T16:00:00Z",
    ]
    persisted = [
        json.loads(line)
        for line in observations_file.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["cursor"] for row in persisted] == [1, 2]


def test_export_dashboard_includes_receipt_history(tmp_path) -> None:
    receipt_dir = tmp_path / "receipts"
    receipt_dir.mkdir()
    (receipt_dir / "2026-12-03T09-00-00Z.json").write_text(
        json.dumps(
            {
                "origin_time": "2026-12-03T09:45:00Z",
                "submitted_at": "2026-12-03T09:36:00Z",
                "predictions": [
                    {
                        "building_id": "classroom",
                        "horizon_hours": 6,
                        "demand_kw": 139.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (receipt_dir / "2026-12-03T10-00-00Z.json").write_text(
        json.dumps(
            {
                "origin_time": "2026-12-03T10:00:00Z",
                "submitted_at": "2026-12-03T09:50:00Z",
                "predictions": [
                    {
                        "building_id": "classroom",
                        "horizon_hours": 6,
                        "demand_kw": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    transport = httpx.MockTransport(api_response)
    with httpx.Client(base_url="https://api.test", transport=transport) as client:
        dashboard = export_dashboard(
            client,
            tmp_path / "observations.jsonl",
            receipt_dir=receipt_dir,
        )

    forecasts = dashboard["accepted_forecasts"]
    assert len(forecasts) == 3
    older = next(
        row for row in forecasts if row["target_time"] == "2026-12-03T15:45:00Z"
    )
    assert older["prediction_kw"] == 139.0
    assert older["actual_kw"] == 140.0
    assert older["accepted_at"] == "2026-12-03T09:36:00Z"
    api_duplicate = next(
        row for row in forecasts if row["target_time"] == "2026-12-03T16:00:00Z"
    )
    assert api_duplicate["prediction_kw"] == 142.5
    assert api_duplicate["accepted_at"] == "2026-12-03T09:50:00Z"


def test_observations_after_reads_all_pages() -> None:
    calls = []

    def paged_response(request: httpx.Request) -> httpx.Response:
        cursor = int(request.url.params["after"])
        calls.append(cursor)
        end = min(cursor + 96, 200)
        rows = [
            {
                "cursor": item,
                "timestamp": f"2026-12-03T{item // 60:02d}:{item % 60:02d}:00Z",
                "demand_kw": {},
            }
            for item in range(cursor + 1, end + 1)
        ]
        return httpx.Response(
            200,
            json={
                "data": rows,
                "next_cursor": end,
                "has_more": end < 200,
            },
        )

    transport = httpx.MockTransport(paged_response)
    with httpx.Client(base_url="https://api.test", transport=transport) as client:
        rows = observations_after(client, cursor=0, latest_cursor=200)

    assert calls == [0, 96, 192]
    assert len(rows) == 200
    assert rows[-1]["cursor"] == 200


def test_load_model_curve_for_dashboard(tmp_path) -> None:
    curve_file = tmp_path / "model-curve.json"
    curve = {
        "origin": "2026-12-03T16:00:00Z",
        "generated_at": "2026-12-03T16:08:00Z",
        "model_version": "ridge-test",
        "forecasts": [
            {"building": "classroom", "horizon_hours": 1, "demand_kw": 145.0},
            {"building": "classroom", "horizon_hours": 168, "demand_kw": 150.0},
        ],
    }
    curve_file.write_text(json.dumps(curve), encoding="utf-8")

    assert load_model_curve(curve_file) == curve
    assert load_model_curve(tmp_path / "missing.json") is None


def test_scoreboard_team_must_match_api_identity(tmp_path) -> None:
    observations_file = tmp_path / "observations.jsonl"
    observations_file.write_text("", encoding="utf-8")

    def wrong_team_response(request: httpx.Request) -> httpx.Response:
        response = api_response(request)
        if request.url.path == "/v1/scoreboard":
            return httpx.Response(
                200,
                json={
                    "teams": [
                        {"team_id": "another-team"},
                        {"team_id": "instructor-team"},
                    ]
                },
            )
        return response

    transport = httpx.MockTransport(wrong_team_response)
    with httpx.Client(base_url="https://api.test", transport=transport) as client:
        with pytest.raises(ValueError, match="Could not identify"):
            export_dashboard(client, observations_file, receipt_dir=tmp_path / "receipts")
