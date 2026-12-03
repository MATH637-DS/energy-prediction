"""Build and submit one forecast bundle for the current round.

uv run submit-forecast [--dry-run]

Steps (see documentation/API_Guide.pdf, sections 3-4):
1. GET /v1/status. Stop if the window is closed (unless --dry-run).
2. Stop if this round already has a saved receipt.
3. Reuse this round's saved bundle if one exists (a retry must be identical);
   otherwise predict with the models from ``train-models`` and save the bundle.
   Any prediction the model can't make falls back to demand one week earlier,
   then to the latest published reading; fallbacks are logged.
4. POST the saved bytes, retrying the same body on network/server errors until
   shortly before the deadline. Save the receipt.

Files (all under data/, which is git-ignored):
  submissions/<origin>.json    the exact body sent
  receipts/<origin>.json       the API's receipt
  submission_log.jsonl         one line per run: outcome, fallbacks, errors
  submissions/dry_run/         bundles from --dry-run (never sent or reused)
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
from energy_prediction.features import HORIZONS, FeatureBuilder
from energy_prediction.training import Key, load_current

SUBMISSIONS_DIR = DATA_DIR / "submissions"
DRY_RUN_DIR = SUBMISSIONS_DIR / "dry_run"
RECEIPTS_DIR = DATA_DIR / "receipts"
LOG_FILE = DATA_DIR / "submission_log.jsonl"

MIN_KW, MAX_KW = 0.0, 100_000.0
MODEL_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")
STOP_RETRYING_BEFORE_DEADLINE = timedelta(seconds=30)
RETRY_WAIT_SECONDS = 10


# ---- building the bundle --------------------------------------------------


def predict_one(model: BaseEstimator | None, row: pd.DataFrame) -> tuple[float, str]:
    """Prediction for one live feature row and where it came from.

    Source is "model", "fallback_week_lag" or "fallback_latest_reading".
    """
    if model is not None:
        try:
            value = float(model.predict(row)[0])
            if math.isfinite(value) and MIN_KW <= value <= MAX_KW:
                return value, "model"
        except Exception:  # noqa: BLE001 - any model failure falls back
            pass
    for column, source in (
        ("demand_week_lag", "fallback_week_lag"),
        ("demand_day_lag", "fallback_latest_reading"),
    ):
        value = float(row[column].iloc[0])
        if math.isfinite(value) and MIN_KW <= value <= MAX_KW:
            return value, source
    raise ValueError("no model prediction and no recent demand to fall back on")


def make_bundle(
    origin: pd.Timestamp,
    version: str,
    models: dict[Key, BaseEstimator],
    builder: FeatureBuilder,
) -> tuple[dict[str, Any], dict[str, str]]:
    """The request body for ``origin`` plus the source of each prediction."""
    predictions = []
    sources: dict[str, str] = {}
    for building in BUILDINGS:
        for horizon in HORIZONS:
            row = builder.build_live(building, horizon, origin)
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
    """Raise ValueError unless the bundle meets the API's rules."""
    if set(bundle) != {"origin_time", "model_version", "predictions"}:
        raise ValueError(f"unexpected fields: {sorted(bundle)}")
    if not MODEL_VERSION_RE.match(bundle["model_version"]):
        raise ValueError(f"invalid model_version: {bundle['model_version']!r}")
    pairs = [(p["building_id"], p["horizon_hours"]) for p in bundle["predictions"]]
    expected = {(b, h) for b in BUILDINGS for h in HORIZONS}
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError(f"need exactly one prediction per building/horizon: {pairs}")
    for p in bundle["predictions"]:
        value = p["demand_kw"]
        if not (isinstance(value, float) and math.isfinite(value)):
            raise ValueError(f"non-finite prediction: {p}")
        if not MIN_KW <= value <= MAX_KW:
            raise ValueError(f"prediction out of range: {p}")


# ---- files ------------------------------------------------------------------


def iso(ts: pd.Timestamp | datetime) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def file_name(origin: pd.Timestamp) -> str:
    """e.g. 2026-12-02T12-00-00Z.json (no colons, so it also works on Windows)."""
    return iso(origin).replace(":", "-") + ".json"


def write_json(path: Path, data: Any) -> bytes:
    """Write ``data`` and return the exact bytes written."""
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


# ---- talking to the API -----------------------------------------------------


def post_bundle(
    client: httpx.Client, body: bytes, deadline: datetime, now=lambda: datetime.now(UTC)
) -> tuple[int | None, Any, list[str]]:
    """POST the exact ``body``, retrying it unchanged until near the deadline.

    Returns (status code or None, response JSON or None, errors seen).
    Retries on network errors, 429 and 5xx; any other status is final.
    """
    errors: list[str] = []
    stop_at = deadline - STOP_RETRYING_BEFORE_DEADLINE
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
        if now() + timedelta(seconds=wait) >= stop_at:
            return None, None, errors + ["stopped retrying: deadline too close"]
        time.sleep(wait)


def run(dry_run: bool = False, transport: httpx.BaseTransport | None = None) -> int:
    """One submission attempt. Returns a process exit code.

    ``transport`` lets tests replace the network with a fake API.
    """
    api_key, base_url = load_credentials()
    if not api_key or not base_url:
        print("API_KEY and API_BASE_URL must be set in .env", file=sys.stderr)
        return 1
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(
        base_url=base_url, headers=headers, timeout=30, transport=transport
    ) as client:
        r = get(client, "/v1/status")
        r.raise_for_status()
        round_ = r.json()["forecast_round"]
        origin = pd.Timestamp(round_["origin_time"])
        deadline = pd.Timestamp(round_["deadline"]).to_pydatetime()
        base = {"origin_time": iso(origin), "dry_run": dry_run}

        receipt_path = RECEIPTS_DIR / file_name(origin)
        if not dry_run and receipt_path.exists():
            log({**base, "outcome": "skipped", "reason": "receipt already saved"})
            return 0
        if not dry_run and not round_["submission_open"]:
            log({**base, "outcome": "skipped", "reason": "window not open"})
            return 0

        bundle_path = (DRY_RUN_DIR if dry_run else SUBMISSIONS_DIR) / file_name(origin)
        if not dry_run and bundle_path.exists():
            # A previous attempt for this round may have reached the API:
            # resend exactly the same bytes (API guide section 4).
            body = bundle_path.read_bytes()
            bundle = json.loads(body)
            sources = {"reused_saved_bundle": "true"}
        else:
            try:
                version, models, _ = load_current()
            except FileNotFoundError as e:
                print(f"WARNING: {e}; every prediction will use the fallback")
                version, models = "fallback-seasonal-naive", {}
            demand = load_demand()
            builder = FeatureBuilder(demand, load_forecasts().table)
            bundle, sources = make_bundle(origin, version, models, builder)
            body = write_json(bundle_path, bundle)
            base["latest_reading"] = iso(demand.index.max())

        base["model_version"] = bundle["model_version"]
        base["sources"] = sources
        if dry_run:
            log({**base, "outcome": "dry_run", "bundle_file": str(bundle_path)})
            for p in bundle["predictions"]:
                print(f"  {p['building_id']:<11} {p['horizon_hours']:>2}h  {p['demand_kw']:>9.2f} kW")
            return 0

        status, payload, errors = post_bundle(client, body, deadline)
        if status in (200, 201):
            write_json(receipt_path, payload)
            log({**base, "outcome": "accepted", "http_status": status,
                 "submission_id": payload.get("submission_id"),
                 "duplicate": payload.get("duplicate"), "errors": errors})
            return 0
        log({**base, "outcome": "failed", "http_status": status,
             "response": payload, "errors": errors})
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
    except Exception as e:  # noqa: BLE001 - always leave a log line
        log({"outcome": "error", "dry_run": args.dry_run, "error": repr(e)})
        raise
    sys.exit(code)


if __name__ == "__main__":
    main()
