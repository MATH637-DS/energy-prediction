"""Write the 1 h - 1 week forecast curve for every building, for the dashboard.

uv run forecast-curve

Uses the models ``train-models`` saved (one per building and anchor horizon,
features.ANCHORS) and blends neighbouring anchors for the hours in between
(modeling.forecast_curve). Writes data/curves/latest.json (git-ignored):

  {"origin", "generated_at", "model_version",
   "forecasts": [{"building", "horizon_hours", "target_time", "demand_kw"}, ...]}

When GITHUB_TOKEN and GITHUB_REPOSITORY are configured in .env, also publishes
the curve and archived accepted forecasts for the GitHub Pages dashboard.
demand_kw is null where an input was missing.
"""

from __future__ import annotations

import base64
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.config import DATA_DIR, ROOT
from energy_prediction.ridge.features import ANCHORS
from energy_prediction.ridge.modeling import forecast_curve
from energy_prediction.submission.submit import (
    iso,
    load_accepted_submission_history,
    write_json,
)
from energy_prediction.training import load_current

CURVE_FILE = DATA_DIR / "curves" / "latest.json"
DASHBOARD_CURVE_PATH = "docs/data/model-curve.json"
DASHBOARD_SUBMISSION_HISTORY_DIR = "docs/data/submission-history"


def anchor_models(models: dict[tuple[str, int], Any], building: str) -> dict[int, Any]:
    """{horizon: model} for one building; raises if a version predates the anchors."""
    found = {h: m for (b, h), m in models.items() if b == building}
    missing = sorted(set(ANCHORS) - set(found))
    if missing:
        raise ValueError(
            f"{building}: no model for horizons {missing}; rerun `train-models`"
        )
    return found


def build_curve(
    models: dict[tuple[str, int], Any],
    version: str,
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    origin: pd.Timestamp,
) -> dict[str, Any]:
    """The JSON-ready curve for every building from one origin."""
    # Each of the 840 feature rows re-sorts its inputs, so keep only what the
    # features can use: 15 days of demand (two-week lag + 24 h mean) and the
    # snapshots from the last 2 days (only the newest by the cutoff is used).
    demand = demand[demand.index >= origin - pd.Timedelta(days=15)]
    forecasts = forecasts[forecasts["received_at"] >= origin - pd.Timedelta(days=2)]
    rows = []
    for building in BUILDINGS:
        curve = forecast_curve(
            anchor_models(models, building), demand, forecasts, building, origin
        )
        for r in curve.itertuples():
            kw = float(r.prediction_kw)
            rows.append(
                {
                    "building": building,
                    "horizon_hours": int(r.horizon),
                    "target_time": iso(r.target_time),
                    "demand_kw": round(kw, 2) if math.isfinite(kw) else None,
                }
            )
    return {
        "origin": iso(origin),
        "generated_at": iso(datetime.now(UTC)),
        "model_version": version,
        "forecasts": rows,
    }


def publish_github_json(
    document: dict[str, Any],
    path: str,
    client: httpx.Client,
    repository: str,
    branch: str,
    message: str,
) -> None:
    """Create or update a JSON file in the repository."""
    api_path = f"/repos/{repository}/contents/{path}"
    content = json.dumps(document, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    existing = client.get(api_path, params={"ref": branch})
    if existing.status_code == 404:
        sha = None
    else:
        existing.raise_for_status()
        payload = existing.json()
        sha = payload.get("sha")
        if not isinstance(sha, str):
            raise ValueError(f"GitHub file response for {path} must include its SHA")
        encoded_content = payload.get("content")
        if (
            payload.get("encoding") == "base64"
            and isinstance(encoded_content, str)
            and base64.b64decode(encoded_content) == content
        ):
            return

    body = {
        "message": message,
        "content": base64.b64encode(content).decode("ascii"),
        "branch": branch,
    }
    if sha is not None:
        body["sha"] = sha
    response = client.put(api_path, json=body)
    response.raise_for_status()


def publish_curve(
    curve: dict[str, Any],
    client: httpx.Client,
    repository: str,
    branch: str = "main",
) -> None:
    """Publish the latest curve where the Pages workflow can bundle it."""
    publish_github_json(
        curve,
        DASHBOARD_CURVE_PATH,
        client,
        repository,
        branch,
        f"Update model forecast curve ({curve['origin']})",
    )


def publish_submission_history(
    submissions: list[dict[str, Any]],
    client: httpx.Client,
    repository: str,
    branch: str = "main",
) -> None:
    """Publish accepted forecast bundles as monthly Pages data files."""
    by_month: dict[str, list[dict[str, Any]]] = {}
    for submission in submissions:
        origin = submission.get("origin_time")
        if not isinstance(origin, str):
            raise ValueError("Archived submission must include origin_time")
        month = pd.Timestamp(origin).strftime("%Y-%m")
        by_month.setdefault(month, []).append(submission)

    for month, monthly_submissions in sorted(by_month.items()):
        publish_github_json(
            {"submissions": monthly_submissions},
            f"{DASHBOARD_SUBMISSION_HISTORY_DIR}/{month}.json",
            client,
            repository,
            branch,
            f"Update accepted forecast history ({month})",
        )


def main(path: Path = CURVE_FILE) -> None:
    load_dotenv(ROOT / ".env")
    version, models, _ = load_current()
    origin = pd.Timestamp.now(tz="UTC").floor("h")
    curve = build_curve(models, version, load_demand(), load_forecasts().table, origin)
    write_json(path, curve)
    github_token = os.environ.get("GITHUB_TOKEN")
    github_repository = os.environ.get("GITHUB_REPOSITORY")
    if github_token and github_repository:
        github_branch = os.environ.get("GITHUB_BRANCH", "main")
        submission_history = load_accepted_submission_history()
        with httpx.Client(
            base_url="https://api.github.com",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {github_token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
        ) as client:
            publish_curve(curve, client, github_repository, github_branch)
            publish_submission_history(
                submission_history, client, github_repository, github_branch
            )
        print(
            f"Published dashboard curve and {len(submission_history)} archived "
            f"accepted submissions to "
            f"{github_repository}/{DASHBOARD_CURVE_PATH}"
        )
    elif github_token or github_repository:
        raise RuntimeError(
            "Set both GITHUB_TOKEN and GITHUB_REPOSITORY to publish the dashboard curve"
        )
    else:
        print(
            "Dashboard curve and accepted submission history were not published; "
            "configure GITHUB_TOKEN and GITHUB_REPOSITORY in .env"
        )
    missing = sum(f["demand_kw"] is None for f in curve["forecasts"])
    print(
        f"Wrote {len(curve['forecasts'])} forecasts from {curve['origin']} "
        f"({version}, {missing} missing) to {path}"
    )


if __name__ == "__main__":
    main()
