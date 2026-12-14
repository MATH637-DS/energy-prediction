import base64
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.curve import anchor_models, build_curve, publish_curve
from energy_prediction.ridge.features import ANCHORS, MAX_HORIZON


class Constant:
    """Stand-in fitted model that always predicts ``value``."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def saved_models():
    return {(b, h): Constant(100.0 + h) for b in BUILDINGS for h in ANCHORS}


def test_curve_has_every_building_and_horizon(synthetic_data) -> None:
    demand, forecasts = synthetic_data
    origin = demand.index[-1].floor("h") - pd.Timedelta(days=1)
    curve = build_curve(saved_models(), "v-test", demand, forecasts, origin)

    rows = curve["forecasts"]
    assert len(rows) == len(BUILDINGS) * MAX_HORIZON
    assert curve["origin"] == origin.strftime("%Y-%m-%dT%H:%M:%SZ")
    six = next(
        r for r in rows if r["building"] == "residence" and r["horizon_hours"] == 6
    )
    assert six["demand_kw"] == 106.0
    # Synthetic snapshots stop early, so long horizons are null; the JSON is valid.
    assert any(r["demand_kw"] is None for r in rows)
    json.dumps(curve, allow_nan=False)


def test_models_without_anchors_ask_for_retraining() -> None:
    old = {(b, h): Constant(1.0) for b in BUILDINGS for h in (6, 24)}
    with pytest.raises(ValueError, match="train-models"):
        anchor_models(old, "residence")


@pytest.mark.parametrize("existing_sha", [None, "existing-sha"])
def test_publish_curve_creates_or_updates_github_contents(existing_sha) -> None:
    curve = {
        "origin": "2026-12-03T16:00:00Z",
        "forecasts": [
            {"building": "classroom", "horizon_hours": 1, "demand_kw": 145.0}
        ],
    }
    requests = []

    def github_response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            if existing_sha is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"sha": existing_sha})
        return httpx.Response(200, json={"content": {"sha": "new-sha"}})

    transport = httpx.MockTransport(github_response)
    with httpx.Client(
        base_url="https://api.github.test", transport=transport
    ) as client:
        publish_curve(curve, client, "jhcooper/energy-prediction")

    assert [request.method for request in requests] == ["GET", "PUT"]
    assert requests[0].url.path.endswith("/docs/data/model-curve.json")
    payload = json.loads(requests[1].content)
    assert payload.get("sha") == existing_sha
    assert payload["branch"] == "main"
    published = json.loads(base64.b64decode(payload["content"]))
    assert published == curve
