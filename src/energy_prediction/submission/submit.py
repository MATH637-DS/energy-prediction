"""Build and submit one forecast bundle for the current round.

uv run submit-forecast [--dry-run]

Files written under data/ (git-ignored):
  submissions/<origin>.json   the exact body sent; resent unchanged on retries
  receipts/<origin>.json      the API's receipt
  submission_log.jsonl        one line per run
  submissions/dry_run/        --dry-run bundles, never sent or reused
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from sklearn.base import BaseEstimator

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.collection.demand import get, load_credentials
from energy_prediction.config import DATA_DIR
from energy_prediction.ridge.features import HORIZONS, live_features
from energy_prediction.training import Key, load_current

SUBMISSIONS_DIR = DATA_DIR / "submissions"
DRY_RUN_DIR = SUBMISSIONS_DIR / "dry_run"
RECEIPTS_DIR = DATA_DIR / "receipts"
LOG_FILE = DATA_DIR / "submission_log.jsonl"

MIN_KW, MAX_KW = 0.0, 100_000.0
MODEL_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")
STOP_BEFORE_DEADLINE = timedelta(seconds=30)
RETRY_WAIT_SECONDS = 10
FALLBACKS = (
    ("demand_week_lag", "fallback_week_lag"),
    ("demand_day_lag", "fallback_latest_reading"),
)


def is_valid_kw(value: float) -> bool:
    return math.isfinite(value) and MIN_KW <= value <= MAX_KW


def predict_one(model: BaseEstimator | None, row: pd.DataFrame) -> tuple[float, str]:
    """Prediction for one live feature row, and whether it came from the model
    or a fallback (demand one week earlier, then the latest reading)."""
    if model is not None:
        try:
            value = float(model.predict(row)[0])
        except Exception:  # any model failure falls back; logged in "sources"
            value = math.nan
        if is_valid_kw(value):
            return value, "model"
    for column, source in FALLBACKS:
        value = float(row[column].iloc[0])
        if is_valid_kw(value):
            return value, source
    raise ValueError("no model prediction and no recent demand to fall back on")


def make_bundle(
    origin: pd.Timestamp,
    version: str,
    models: dict[Key, BaseEstimator],
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, str]]:
    """The request body for ``origin`` and the source of each prediction."""
    predictions = []
    sources = {}
    for building in BUILDINGS:
        for horizon in HORIZONS:
            row = live_features(demand, forecasts, building, horizon, origin)
            value, source = predict_one(models.get((building, horizon)), row)
            predictions.append(
                {
                    "building_id": building,
                    "horizon_hours": horizon,
                    "demand_kw": round(value, 2),
                }
            )
            sources[f"{building}_{horizon}h"] = source
    bundle = {
        "origin_time": iso(origin),
        "model_version": version,
        "predictions": predictions,
    }
    validate_bundle(bundle)
    return bundle, sources


def validate_bundle(bundle: dict[str, Any]) -> None:
    """Raise ValueError unless the bundle follows the API's rules."""
    if set(bundle) != {"origin_time", "model_version", "predictions"}:
        raise ValueError(f"unexpected fields: {sorted(bundle)}")
    if not MODEL_VERSION_RE.match(bundle["model_version"]):
        raise ValueError(f"invalid model_version: {bundle['model_version']!r}")
    pairs = [(p["building_id"], p["horizon_hours"]) for p in bundle["predictions"]]
    expected = {(b, h) for b in BUILDINGS for h in HORIZONS}
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError(f"need one prediction per building and horizon: {pairs}")
    for p in bundle["predictions"]:
        if not is_valid_kw(p["demand_kw"]):
            raise ValueError(f"invalid demand_kw: {p}")


def iso(ts: pd.Timestamp | datetime) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def file_name(origin: pd.Timestamp) -> str:
    """e.g. 2026-12-02T12-00-00Z.json (no colons, so it also works on Windows)."""
    return iso(origin).replace(":", "-") + ".json"


def load_accepted_submission_history() -> list[dict[str, Any]]:
    """Load accepted forecast bundles from the server's saved submissions."""
    accepted_at_by_origin = {}
    if LOG_FILE.is_file():
        for line_number, line in enumerate(
            LOG_FILE.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("outcome") != "accepted":
                continue
            origin = record.get("origin_time")
            accepted_at = record.get("logged_at")
            if not isinstance(origin, str) or not isinstance(accepted_at, str):
                raise ValueError(
                    f"{LOG_FILE}:{line_number}: accepted submission log "
                    "must include origin_time and logged_at"
                )
            accepted_at_by_origin[origin] = accepted_at

    history = []
    for path in sorted(SUBMISSIONS_DIR.glob("*.json")):
        if not (RECEIPTS_DIR / path.name).is_file():
            continue
        bundle = json.loads(path.read_text(encoding="utf-8"))
        validate_bundle(bundle)
        origin = bundle["origin_time"]
        history.append(
            {
                "origin_time": origin,
                "submitted_at": accepted_at_by_origin.get(origin),
                "predictions": bundle["predictions"],
            }
        )
    return sorted(history, key=lambda submission: submission["origin_time"])


def write_json(path: Path, data: Any) -> bytes:
    """Write ``data`` atomically and return the exact bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, indent=2).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)
    return body


def log(record: dict[str, Any]) -> None:
    record = {"logged_at": iso(datetime.now(UTC)), **record}
    print(json.dumps(record))
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def post_bundle(
    client: httpx.Client, body: bytes, deadline: datetime
) -> tuple[int | None, Any, list[str]]:
    """POST ``body``, resending it unchanged on network errors, 429 and 5xx
    until shortly before the deadline.

    Returns (status code or None, response JSON, errors seen).
    """
    errors: list[str] = []
    while True:
        try:
            r = client.post(
                "/v1/predictions",
                content=body,
                headers={"Content-Type": "application/json"},
            )
        except httpx.TransportError as e:
            errors.append(f"network error: {e!r}")
            wait = RETRY_WAIT_SECONDS
        else:
            try:
                payload = r.json()
            except ValueError:
                payload = {"raw": r.text[:500]}
            if r.status_code == 429:
                errors.append("429 rate limited")
                wait = int(r.headers.get("Retry-After", RETRY_WAIT_SECONDS))
            elif r.status_code >= 500:
                errors.append(f"{r.status_code}: {payload}")
                wait = RETRY_WAIT_SECONDS
            else:
                return r.status_code, payload, errors
        retry_at = datetime.now(UTC) + timedelta(seconds=wait)
        if retry_at >= deadline - STOP_BEFORE_DEADLINE:
            return None, None, [*errors, "stopped retrying: deadline too close"]
        time.sleep(wait)


def new_bundle(
    origin: pd.Timestamp, path: Path
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Predict, save the bundle to ``path``, and return (body, bundle, log info)."""
    try:
        version, models, _ = load_current()
    except FileNotFoundError as e:
        print(f"WARNING: {e}; every prediction will use the fallback")
        version, models = "fallback-seasonal-naive", {}
    demand = load_demand()
    forecasts = load_forecasts().table
    bundle, sources = make_bundle(origin, version, models, demand, forecasts)
    info = {"latest_reading": iso(demand.index.max()), "sources": sources}
    return write_json(path, bundle), bundle, info


def run(dry_run: bool = False, transport: httpx.BaseTransport | None = None) -> int:
    """One submission attempt; returns an exit code.

    ``transport`` lets tests replace the network with a fake API.
    """
    api_key, base_url = load_credentials()
    if not api_key or not base_url:
        print("API_KEY and API_BASE_URL must be set in .env", file=sys.stderr)
        return 1
    with httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30,
        transport=transport,
    ) as client:
        r = get(client, "/v1/status")
        r.raise_for_status()
        round_ = r.json()["forecast_round"]
        origin = pd.Timestamp(round_["origin_time"])
        entry: dict[str, Any] = {"origin_time": iso(origin), "dry_run": dry_run}

        if dry_run:
            path = DRY_RUN_DIR / file_name(origin)
            _, bundle, info = new_bundle(origin, path)
            log({**entry, **info, "outcome": "dry_run", "bundle_file": str(path)})
            for p in bundle["predictions"]:
                name, hours, kw = p["building_id"], p["horizon_hours"], p["demand_kw"]
                print(f"  {name:<11} {hours:>2}h  {kw:>9.2f} kW")
            return 0

        receipt_path = RECEIPTS_DIR / file_name(origin)
        if receipt_path.exists():
            log({**entry, "outcome": "skipped", "reason": "receipt already saved"})
            return 0
        if not round_["submission_open"]:
            log({**entry, "outcome": "skipped", "reason": "window not open"})
            return 0

        path = SUBMISSIONS_DIR / file_name(origin)
        if path.exists():
            # An earlier attempt may have reached the API, so resend it as is.
            body = path.read_bytes()
            bundle, info = json.loads(body), {"reused_saved_bundle": True}
        else:
            body, bundle, info = new_bundle(origin, path)
        entry |= {"model_version": bundle["model_version"], **info}

        deadline = pd.Timestamp(round_["deadline"]).to_pydatetime()
        status, payload, errors = post_bundle(client, body, deadline)
        if status in (200, 201):
            write_json(receipt_path, payload)
            log(
                {
                    **entry,
                    "outcome": "accepted",
                    "http_status": status,
                    "submission_id": payload.get("submission_id"),
                    "errors": errors,
                }
            )
            return 0
        log(
            {
                **entry,
                "outcome": "failed",
                "http_status": status,
                "response": payload,
                "errors": errors,
            }
        )
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and save a bundle for the next round without sending it",
    )
    args = parser.parse_args()
    try:
        code = run(dry_run=args.dry_run)
    except Exception as e:
        log({"outcome": "error", "dry_run": args.dry_run, "error": repr(e)})
        raise
    sys.exit(code)


if __name__ == "__main__":
    main()
