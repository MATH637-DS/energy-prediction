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
DASHBOARD_CURVE_FILE = ROOT / "docs" / "data" / "model-curve.json"
DASHBOARD_SUBMISSION_HISTORY_DIR = ROOT / "docs" / "data" / "submission-history"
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


def observations_after(
    client: httpx.Client, cursor: int, latest_cursor: int
) -> list[dict[str, Any]]:
    observations = []
    while cursor < latest_cursor:
        page = get_json(
            client,
            "/v1/observations",
            {"after": cursor, "limit": OBSERVATION_PAGE_SIZE},
        )
        rows = page.get("data")
        next_cursor = page.get("next_cursor")
        has_more = page.get("has_more")
        if not isinstance(rows, list):
            raise ValueError("API observations response must include a data array")
        if not isinstance(next_cursor, int) or isinstance(next_cursor, bool):
            raise ValueError("API observations response must include next_cursor")
        if not isinstance(has_more, bool):
            raise ValueError("API observations response must include has_more")
        if next_cursor <= cursor and has_more:
            raise ValueError("API observations cursor did not advance")
        observations.extend(rows)
        cursor = next_cursor
        if not has_more:
            break
    if cursor < latest_cursor:
        raise ValueError(
            "API observations ended before the latest reading cursor "
            f"({cursor} < {latest_cursor})"
        )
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


def save_observations(path: Path, observations: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in observations),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def load_model_curve(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    curve = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(curve, dict)
        or not isinstance(curve.get("origin"), str)
        or not isinstance(curve.get("generated_at"), str)
        or not isinstance(curve.get("forecasts"), list)
    ):
        raise TypeError(
            f"{path}: model curve must contain origin, generated_at, "
            "and a forecasts array"
        )
    return curve


def load_submission_history(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    submissions = []
    for path in sorted(directory.glob("*.json")):
        archive = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(archive, dict) or not isinstance(
            archive.get("submissions"), list
        ):
            raise TypeError(
                f"{path}: submission history must contain a submissions array"
            )
        for submission in archive["submissions"]:
            if (
                not isinstance(submission, dict)
                or not isinstance(submission.get("origin_time"), str)
                or not isinstance(submission.get("predictions"), list)
            ):
                raise TypeError(
                    f"{path}: each archived submission must include origin_time "
                    "and a predictions array"
                )
            parse_time(submission["origin_time"])
            submitted_at = submission.get("submitted_at")
            if submitted_at is not None and not isinstance(submitted_at, str):
                raise TypeError(f"{path}: submitted_at must be a string or null")
            submissions.append(submission)
    return submissions


def merge_submissions(
    archived: list[dict[str, Any]], recent: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    by_origin = {
        timestamp_text(parse_time(submission["origin_time"])): submission
        for submission in archived
    }
    for submission in recent:
        by_origin[timestamp_text(parse_time(submission["origin_time"]))] = submission
    return sorted(
        by_origin.values(), key=lambda submission: parse_time(submission["origin_time"])
    )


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


def submission_forecasts(
    submissions: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    actuals = {
        (timestamp_text(parse_time(row["timestamp"])), building_id): row
        for row in observations
        for building_id in BUILDINGS
    }
    accepted_forecasts = []

    for submission in submissions:
        origin = parse_time(submission["origin_time"])
        submitted_at_value = submission.get("submitted_at")
        if submitted_at_value is not None and not isinstance(
            submitted_at_value, str
        ):
            raise TypeError("API submission submitted_at must be a string or null")
        submitted_at = (
            timestamp_text(parse_time(submitted_at_value))
            if submitted_at_value is not None
            else None
        )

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
                    "accepted_at": submitted_at,
                    "actual_kw": actual_kw,
                }
            )

    return accepted_forecasts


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
        "coverage",
    }
    missing_fields = required_overall_fields - overall.keys()
    if missing_fields:
        raise ValueError(
            "API scoreboard team is missing aggregate fields: "
            + ", ".join(sorted(missing_fields))
        )

    by_horizon = team.get("by_horizon", {})
    if not isinstance(by_horizon, dict):
        raise ValueError("API scoreboard team must include by_horizon metrics")
    by_building = team.get("by_building", {})
    if not isinstance(by_building, dict):
        raise ValueError("API scoreboard team must include by_building metrics")

    def summary_data(
        summary: dict[str, Any], context: str
    ) -> dict[str, Any]:
        missing_fields = required_overall_fields - summary.keys()
        if missing_fields:
            raise ValueError(
                f"API scoreboard {context} is missing fields: "
                + ", ".join(sorted(missing_fields))
            )
        return {
            "mae_kw": summary.get("mae_kw"),
            "rmse_kw": summary.get("rmse_kw"),
            "submitted_predictions": summary.get("submitted_predictions"),
            "eligible_predictions": summary.get("expected_predictions"),
            "coverage": summary.get("coverage"),
        }

    horizon_summaries = {}
    for horizon, summary in by_horizon.items():
        if not isinstance(summary, dict):
            raise ValueError(
                f"API scoreboard horizon {horizon!r} summary must be an object"
            )
        horizon_summaries[str(horizon)] = summary_data(
            summary, f"horizon {horizon!r}"
        )
    building_summaries = {}
    for building_id, summary in by_building.items():
        if not isinstance(summary, dict):
            raise ValueError(
                f"API scoreboard building {building_id!r} summary must be an object"
            )
        building_summaries[building_id] = summary_data(
            summary, f"building {building_id!r}"
        )

    return {
        "evaluation_period": {
            "start": scoreboard.get("origin_from"),
            "end": scoreboard.get("origin_to_exclusive"),
        },
        "overall": summary_data(overall, "overall summary"),
        "by_horizon": horizon_summaries,
        "by_building": building_summaries,
    }


def export_dashboard(
    client: httpx.Client,
    observations_file: Path = OBSERVATIONS_FILE,
    configured_team_id: str | None = None,
    persist_observations: bool = False,
    model_curve_file: Path = DASHBOARD_CURVE_FILE,
    seed_observations_file: Path | None = None,
    submission_history_dir: Path = DASHBOARD_SUBMISSION_HISTORY_DIR,
) -> dict[str, Any]:
    status = get_json(client, "/v1/status")
    latest_reading = status.get("latest_reading")
    if latest_reading is not None and not isinstance(latest_reading, dict):
        raise ValueError("API latest_reading must be an object or null")

    saved = load_saved_observations(observations_file)
    if seed_observations_file is not None:
        saved = merge_observations(
            saved, load_saved_observations(seed_observations_file)
        )
    if latest_reading is None:
        recent = []
    else:
        latest_cursor = latest_reading.get("cursor")
        if (
            not isinstance(latest_cursor, int)
            or isinstance(latest_cursor, bool)
            or latest_cursor < 1
        ):
            raise ValueError("API latest_reading must include a positive cursor")
        saved_cursor = max(
            (
                row["cursor"]
                for row in saved
                if isinstance(row.get("cursor"), int)
                and not isinstance(row.get("cursor"), bool)
            ),
            default=0,
        )
        recent = observations_after(client, saved_cursor, latest_cursor)
    observations = merge_observations(saved, recent)
    if persist_observations:
        save_observations(observations_file, observations)
    rows = history_rows(observations)
    submissions_response = get_json(client, "/v1/submissions")
    submissions = submissions_response.get("submissions")
    if not isinstance(submissions, list):
        raise ValueError("API submissions response must include a submissions array")
    for submission in submissions:
        if (
            not isinstance(submission, dict)
            or not isinstance(submission.get("origin_time"), str)
            or not isinstance(submission.get("submitted_at"), str)
            or not isinstance(submission.get("predictions"), list)
        ):
            raise ValueError(
                "API submissions must include origin_time, submitted_at, "
                "and predictions"
            )
    submissions = merge_submissions(
        load_submission_history(submission_history_dir), submissions
    )
    accepted_forecasts = submission_forecasts(submissions, observations)

    scoreboard = get_json(client, "/v1/scoreboard")
    team = scoreboard_team(status, scoreboard, configured_team_id)
    latest_observation = max(
        observations, key=lambda row: parse_time(row["timestamp"]), default=None
    )
    forecast_round = status.get("forecast_round") or {}
    server_time = status.get("server_time")
    if not isinstance(server_time, str):
        raise ValueError("API status response must include server_time")

    submissions_with_times = [
        row for row in submissions if isinstance(row.get("submitted_at"), str)
    ]
    latest_submission = max(
        submissions_with_times,
        key=lambda row: parse_time(row["submitted_at"]),
        default=None,
    )
    dashboard = {
        "updated_at": timestamp_text(parse_time(server_time)),
        "historical_demand": rows,
        "accepted_forecasts": accepted_forecasts,
        "model_curve": load_model_curve(model_curve_file),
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
                }
                if latest_submission is not None
                else None
            ),
            "next_submission_deadline": forecast_round.get("deadline"),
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
    history_file_setting = os.environ.get("DASHBOARD_HISTORY_FILE")
    history_file = (
        Path(history_file_setting) if history_file_setting else OBSERVATIONS_FILE
    )
    seed_history_file = OBSERVATIONS_FILE if history_file_setting else None
    with httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
    ) as client:
        dashboard = export_dashboard(
            client,
            observations_file=history_file,
            configured_team_id=team_id,
            persist_observations=history_file_setting is not None,
            seed_observations_file=seed_history_file,
        )

    DASHBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = DASHBOARD_FILE.with_suffix(".json.tmp")
    temporary_file.write_text(
        json.dumps(dashboard, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_file.replace(DASHBOARD_FILE)
    forecast_count = len(dashboard["accepted_forecasts"])
    print(
        f"Published {forecast_count} accepted predictions and "
        f"{len(dashboard['performance']['by_building'])} building summaries "
        f"to {DASHBOARD_FILE}"
    )


if __name__ == "__main__":
    main()
