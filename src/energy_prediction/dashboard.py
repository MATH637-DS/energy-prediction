"""Build the public dashboard bundle from the authenticated API."""

from __future__ import annotations

import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from energy_prediction.config import DATA_DIR, ROOT

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
DEFAULT_API_BASE_URL = "https://math637-energy-api.dominique637.workers.dev"
OBSERVATIONS_FILE = DATA_DIR / "observations.jsonl"
DASHBOARD_FILE = ROOT / "docs" / "data" / "forecasts.json"
OBSERVATION_PAGE_SIZE = 96


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp must include a timezone: {value!r}")
    return parsed.astimezone(UTC)


def timestamp_text(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def get_json(
    client: httpx.Client, path: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    response = client.get(path, params=params)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object from {path}")
    return payload


def load_saved_observations(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "timestamp" not in row:
                raise ValueError(f"{path}:{line_number}: invalid observation")
            records.append(row)
    return records


def latest_observations(
    client: httpx.Client, latest_reading: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if latest_reading is None:
        return []
    cursor = latest_reading.get("cursor")
    if not isinstance(cursor, int) or cursor < 1:
        raise ValueError("API latest_reading must include a positive cursor")
    page = get_json(
        client,
        "/v1/observations",
        {
            "after": max(0, cursor - OBSERVATION_PAGE_SIZE),
            "limit": OBSERVATION_PAGE_SIZE,
        },
    )
    observations = page.get("data")
    if not isinstance(observations, list):
        raise ValueError("API observations response must include a data array")
    return observations


def merge_observations(
    saved: list[dict[str, Any]], recent: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_timestamp = {
        timestamp_text(parse_time(row["timestamp"])): row for row in saved
    }
    for row in recent:
        by_timestamp[timestamp_text(parse_time(row["timestamp"]))] = row
    return sorted(by_timestamp.values(), key=lambda row: parse_time(row["timestamp"]))


def history_rows(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for observation in observations:
        timestamp = timestamp_text(parse_time(observation["timestamp"]))
        demand = observation.get("demand_kw", {})
        for building_id in BUILDINGS:
            value = demand.get(building_id)
            if isinstance(value, (int, float)) and math.isfinite(value):
                rows.append(
                    {
                        "timestamp": timestamp,
                        "building_id": building_id,
                        "demand_kw": float(value),
                        "quality": observation.get("quality"),
                    }
                )
    return rows


def submission_models(
    submissions: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    actuals = {
        (timestamp_text(parse_time(row["timestamp"])), building_id): row
        for row in observations
        for building_id in BUILDINGS
    }
    models: dict[str, dict[str, Any]] = {}
    accepted_forecasts = []

    for submission in submissions:
        version = submission["model_version"]
        origin = parse_time(submission["origin_time"])
        submitted_at = timestamp_text(parse_time(submission["submitted_at"]))
        model = models.setdefault(
            version,
            {
                "id": version,
                "name": version,
                "generated_at": submitted_at,
                "forecasts": [],
            },
        )
        if parse_time(submitted_at) > parse_time(model["generated_at"]):
            model["generated_at"] = submitted_at

        for prediction in submission["predictions"]:
            building_id = prediction["building_id"]
            horizon = int(prediction["horizon_hours"])
            if building_id not in BUILDINGS or horizon not in (6, 24):
                raise ValueError("Unexpected building or horizon in API submission")
            target_time = timestamp_text(origin + timedelta(hours=horizon))
            prediction_kw = float(prediction["demand_kw"])
            forecast = {
                "target_time": target_time,
                "building_id": building_id,
                "horizon_hours": horizon,
                "prediction_kw": prediction_kw,
            }
            model["forecasts"].append(forecast)
            actual = actuals.get((target_time, building_id))
            actual_kw = (
                float(actual["demand_kw"][building_id])
                if actual is not None and actual.get("scorable", False)
                else None
            )
            accepted_forecasts.append(
                {
                    **forecast,
                    "origin_time": timestamp_text(origin),
                    "model_version": version,
                    "accepted_at": submitted_at,
                    "actual_kw": actual_kw,
                }
            )

    return list(models.values()), accepted_forecasts


def team_identity(status: dict[str, Any]) -> set[str]:
    identities = {
        str(status[key])
        for key in ("team_id", "team_name")
        if status.get(key) is not None
    }
    team = status.get("team")
    if isinstance(team, (str, int)):
        identities.add(str(team))
    elif isinstance(team, dict):
        identities.update(
            str(team[key])
            for key in ("team_id", "id", "team_name", "name")
            if team.get(key) is not None
        )
    return identities


def scoreboard_team(
    status: dict[str, Any],
    scoreboard: dict[str, Any],
    configured_team_id: str | None,
) -> dict[str, Any]:
    teams = scoreboard.get("teams")
    if not isinstance(teams, list):
        raise ValueError("API scoreboard response must include a teams array")
    if configured_team_id:
        identifiers = {configured_team_id}
    else:
        identifiers = team_identity(status)

    def matches(team: dict[str, Any]) -> bool:
        candidates = {
            str(team[key])
            for key in ("team_id", "id", "team_name", "name")
            if team.get(key) is not None
        }
        nested = team.get("team")
        if isinstance(nested, dict):
            candidates.update(
                str(nested[key])
                for key in ("team_id", "id", "team_name", "name")
                if nested.get(key) is not None
            )
        elif isinstance(nested, (str, int)):
            candidates.add(str(nested))
        return bool(candidates & identifiers)

    if identifiers:
        matches_found = [team for team in teams if matches(team)]
        if len(matches_found) == 1:
            return matches_found[0]
        if len(matches_found) > 1:
            raise ValueError("API scoreboard team identity is ambiguous")
    elif len(teams) == 1:
        return teams[0]

    raise ValueError(
        "Could not identify this API key's scoreboard entry; configure API_TEAM_ID"
    )


def performance_data(
    scoreboard: dict[str, Any], team: dict[str, Any]
) -> dict[str, Any]:
    overall = team.get("overall", team)
    if not isinstance(overall, dict):
        raise ValueError("API scoreboard team must include aggregate metrics")
    required_overall_fields = {
        "mae_kw",
        "rmse_kw",
        "expected_predictions",
        "submitted_predictions",
    }
    missing_fields = required_overall_fields - overall.keys()
    if missing_fields:
        raise ValueError(
            "API scoreboard team is missing aggregate fields: "
            + ", ".join(sorted(missing_fields))
        )

    metrics = []
    by_horizon = team.get("by_horizon", {})
    if isinstance(by_horizon, dict):
        for horizon, summary in by_horizon.items():
            if not isinstance(summary, dict):
                continue
            metrics.append(
                {
                    "building_id": "all",
                    "horizon_hours": int(horizon),
                    "mae_kw": summary.get("mae_kw"),
                    "rmse_kw": summary.get("rmse_kw"),
                    "scored_predictions": summary.get("submitted_predictions"),
                }
            )
    by_building = team.get("by_building", {})
    if isinstance(by_building, dict):
        for building_id, summary in by_building.items():
            if not isinstance(summary, dict):
                continue
            metrics.append(
                {
                    "building_id": building_id,
                    "horizon_hours": None,
                    "mae_kw": summary.get("mae_kw"),
                    "rmse_kw": summary.get("rmse_kw"),
                    "scored_predictions": summary.get("submitted_predictions"),
                }
            )

    return {
        "evaluation_period": {
            "start": scoreboard.get("origin_from"),
            "end": scoreboard.get("origin_to_exclusive"),
        },
        "overall": {
            "mae_kw": overall.get("mae_kw"),
            "rmse_kw": overall.get("rmse_kw"),
            "scored_predictions": overall.get("submitted_predictions"),
            "submitted_predictions": overall.get("submitted_predictions"),
            "eligible_predictions": overall.get("expected_predictions"),
        },
        "metrics": metrics,
    }


def export_dashboard(
    client: httpx.Client,
    observations_file: Path = OBSERVATIONS_FILE,
    configured_team_id: str | None = None,
) -> dict[str, Any]:
    status = get_json(client, "/v1/status")
    latest_reading = status.get("latest_reading")
    if latest_reading is not None and not isinstance(latest_reading, dict):
        raise ValueError("API latest_reading must be an object or null")

    saved = load_saved_observations(observations_file)
    recent = latest_observations(client, latest_reading)
    observations = merge_observations(saved, recent)
    rows = history_rows(observations)
    submissions_response = get_json(client, "/v1/submissions")
    submissions = submissions_response.get("submissions")
    if not isinstance(submissions, list):
        raise ValueError("API submissions response must include a submissions array")
    models, accepted_forecasts = submission_models(submissions, observations)

    scoreboard = get_json(client, "/v1/scoreboard")
    team = scoreboard_team(status, scoreboard, configured_team_id)
    latest_observation = max(
        observations, key=lambda row: parse_time(row["timestamp"]), default=None
    )
    forecast_round = status.get("forecast_round") or {}
    server_time = status.get("server_time")
    if not isinstance(server_time, str):
        raise ValueError("API status response must include server_time")

    latest_submission = max(
        submissions,
        key=lambda row: parse_time(row["submitted_at"]),
        default=None,
    )
    dashboard = {
        "updated_at": timestamp_text(parse_time(server_time)),
        "historical_demand": rows,
        "models": models,
        "accepted_forecasts": accepted_forecasts,
        "performance": performance_data(scoreboard, team),
        "system_status": {
            "latest_collected_reading": (
                {
                    "timestamp": timestamp_text(
                        parse_time(latest_observation["timestamp"])
                    ),
                    "demand_kw": latest_observation["demand_kw"],
                }
                if latest_observation is not None
                else None
            ),
            "latest_accepted_submission": (
                {
                    "accepted_at": latest_submission["submitted_at"],
                    "model_version": latest_submission["model_version"],
                }
                if latest_submission is not None
                else None
            ),
            "next_submission_deadline": forecast_round.get("deadline"),
            "errors": None,
        },
    }
    return dashboard


def main() -> None:
    api_key = os.environ.get("API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the API_KEY GitHub Actions secret to publish dashboard results"
        )
    base_url = os.environ.get("API_BASE_URL") or DEFAULT_API_BASE_URL
    team_id = os.environ.get("API_TEAM_ID")
    with httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    ) as client:
        dashboard = export_dashboard(client, configured_team_id=team_id)

    DASHBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = DASHBOARD_FILE.with_suffix(".json.tmp")
    temporary_file.write_text(
        json.dumps(dashboard, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_file.replace(DASHBOARD_FILE)
    forecast_count = sum(len(model["forecasts"]) for model in dashboard["models"])
    print(
        f"Published {len(dashboard['models'])} model versions, {forecast_count} "
        f"accepted predictions, and {len(dashboard['performance']['metrics'])} "
        f"scoreboard summaries to {DASHBOARD_FILE}"
    )


if __name__ == "__main__":
    main()
