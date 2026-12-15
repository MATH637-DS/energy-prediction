import json

import httpx
import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.curve import anchor_models, build_curve, publish_files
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


@pytest.mark.parametrize("conflicts", [0, 1])
def test_publish_files_makes_one_commit_with_every_file(conflicts) -> None:
    files = {
        "docs/data/model-curve.json": {"origin": "2026-12-03T16:00:00Z"},
        "docs/data/server-status.json": {"submissions": {"failed": 0}},
    }
    requests = []

    def github(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if request.method == "GET" and "/git/ref/" in path:
            return httpx.Response(200, json={"object": {"sha": "parent"}})
        if request.method == "GET":
            return httpx.Response(200, json={"tree": {"sha": "base-tree"}})
        if path.endswith("/git/trees"):
            return httpx.Response(201, json={"sha": "new-tree"})
        if path.endswith("/git/commits"):
            return httpx.Response(201, json={"sha": "new-commit"})
        failed = sum(r.method == "PATCH" for r in requests) <= conflicts
        return httpx.Response(422 if failed else 200, json={})

    with httpx.Client(
        base_url="https://api.github.test", transport=httpx.MockTransport(github)
    ) as client:
        publish_files(files, "Update curve", client, "team/repo")

    patches = [r for r in requests if r.method == "PATCH"]
    assert len(patches) == conflicts + 1
    assert patches[-1].url.path == "/repos/team/repo/git/refs/heads/main"
    assert json.loads(patches[-1].content) == {"sha": "new-commit"}
    tree = json.loads(
        next(r for r in requests if r.url.path.endswith("/trees")).content
    )
    assert tree["base_tree"] == "base-tree"
    assert {e["path"]: json.loads(e["content"]) for e in tree["tree"]} == files
    commit = json.loads(
        next(r for r in requests if r.url.path.endswith("/commits")).content
    )
    assert commit == {
        "message": "Update curve",
        "tree": "new-tree",
        "parents": ["parent"],
    }


def test_publish_files_gives_up_after_two_conflicts() -> None:
    def github(request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH":
            return httpx.Response(422, json={})
        return httpx.Response(
            200, json={"object": {"sha": "p"}, "tree": {"sha": "t"}, "sha": "s"}
        )

    with (
        httpx.Client(
            base_url="https://api.github.test", transport=httpx.MockTransport(github)
        ) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        publish_files({"a.json": {}}, "m", client, "team/repo")
