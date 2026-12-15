"""Write the 1 h - 1 week forecast curve for every building, for the dashboard.

uv run forecast-curve

Uses the models ``train-models`` saved (one per building and anchor horizon,
features.ANCHORS) and blends neighbouring anchors for the hours in between
(modeling.forecast_curve). Writes data/curves/latest.json (git-ignored):

  {"origin", "generated_at", "model_version",
   "forecasts": [{"building", "horizon_hours", "target_time", "demand_kw"}, ...]}

When GITHUB_TOKEN and GITHUB_REPOSITORY are configured in .env, also publishes
the curve to docs/data/model-curve.json and a server health summary
(status.py) to docs/data/server-status.json, in one commit, for the dashboard.
demand_kw is null where an input was missing. Never touches submissions.
"""

from __future__ import annotations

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
from energy_prediction.status import build_status
from energy_prediction.submission.submit import iso, write_json
from energy_prediction.training import load_current

CURVE_FILE = DATA_DIR / "curves" / "latest.json"
DASHBOARD_CURVE_PATH = "docs/data/model-curve.json"
SERVER_STATUS_PATH = "docs/data/server-status.json"


def server_status() -> dict[str, Any]:
    """The status summary, or the error that stopped it, so the curve still publishes."""
    try:
        return build_status()
    except Exception as e:  # noqa: BLE001 - a status bug must not block the curve
        return {"generated_at": iso(datetime.now(UTC)), "error": type(e).__name__}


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


def publish_files(
    files: dict[str, Any],
    message: str,
    client: httpx.Client,
    repository: str,
    branch: str = "main",
) -> None:
    """Commit several JSON files in one commit with GitHub's Git Data API."""
    repo = f"/repos/{repository}"
    for attempt in range(2):  # retry once if someone pushed in between
        ref = client.get(f"{repo}/git/ref/heads/{branch}")
        ref.raise_for_status()
        parent = ref.json()["object"]["sha"]
        commit = client.get(f"{repo}/git/commits/{parent}")
        commit.raise_for_status()
        tree = client.post(
            f"{repo}/git/trees",
            json={
                "base_tree": commit.json()["tree"]["sha"],
                "tree": [
                    {
                        "path": path,
                        "mode": "100644",
                        "type": "blob",
                        "content": json.dumps(data, indent=2, allow_nan=False),
                    }
                    for path, data in files.items()
                ],
            },
        )
        tree.raise_for_status()
        new = client.post(
            f"{repo}/git/commits",
            json={
                "message": message,
                "tree": tree.json()["sha"],
                "parents": [parent],
            },
        )
        new.raise_for_status()
        update = client.patch(
            f"{repo}/git/refs/heads/{branch}", json={"sha": new.json()["sha"]}
        )
        if update.status_code != 422 or attempt == 1:
            update.raise_for_status()
            return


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
        with httpx.Client(
            base_url="https://api.github.com",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {github_token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            timeout=30,
        ) as client:
            publish_files(
                {DASHBOARD_CURVE_PATH: curve, SERVER_STATUS_PATH: server_status()},
                f"Update model forecast curve ({curve['origin']})",
                client,
                github_repository,
                github_branch,
            )
        print(
            f"Published {DASHBOARD_CURVE_PATH} and {SERVER_STATUS_PATH} "
            f"to {github_repository}"
        )
    elif github_token or github_repository:
        raise RuntimeError(
            "Set both GITHUB_TOKEN and GITHUB_REPOSITORY to publish the dashboard curve"
        )
    else:
        print(
            "Dashboard curve was not published; configure GITHUB_TOKEN and "
            "GITHUB_REPOSITORY in .env"
        )
    missing = sum(f["demand_kw"] is None for f in curve["forecasts"])
    print(
        f"Wrote {len(curve['forecasts'])} forecasts from {curve['origin']} "
        f"({version}, {missing} missing) to {path}"
    )


if __name__ == "__main__":
    main()
