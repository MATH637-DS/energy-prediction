"""Submission tests against a fake API (httpx.MockTransport); nothing is sent."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS, ForecastLoad
from energy_prediction.collection import demand as collection
from energy_prediction.ridge.features import HORIZONS
from energy_prediction.submission import submit
from energy_prediction.training import fit_models

ORIGIN = pd.Timestamp("2026-11-09T12:00:00Z")  # inside the synthetic data
NAME = "2026-11-09T12-00-00Z.json"


class FailingModel:
    def predict(self, X):
        raise ValueError("Input contains NaN")


class ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, X):
        return np.array([self.value])


def live_row(week: float = 150.0, latest: float = 140.0) -> pd.DataFrame:
    return pd.DataFrame({"demand_week_lag": [week], "demand_day_lag": [latest]})


def good_bundle() -> dict:
    return {
        "origin_time": "2026-11-09T12:00:00Z",
        "model_version": "ridge-20261109-0620",
        "predictions": [
            {"building_id": b, "horizon_hours": h, "demand_kw": 100.0}
            for b in BUILDINGS
            for h in HORIZONS
        ],
    }


def test_predict_one_uses_model() -> None:
    assert submit.predict_one(ConstantModel(123.4), live_row()) == (123.4, "model")


@pytest.mark.parametrize(
    "model", [None, FailingModel(), ConstantModel(float("nan")), ConstantModel(-5.0)]
)
def test_predict_one_falls_back_to_week_lag(model) -> None:
    assert submit.predict_one(model, live_row()) == (150.0, "fallback_week_lag")


def test_predict_one_falls_back_to_latest_reading() -> None:
    value = submit.predict_one(None, live_row(week=np.nan))
    assert value == (140.0, "fallback_latest_reading")


def test_predict_one_gives_up_without_any_data() -> None:
    with pytest.raises(ValueError):
        submit.predict_one(None, live_row(week=np.nan, latest=np.nan))


def test_validate_accepts_good_bundle() -> None:
    submit.validate_bundle(good_bundle())


@pytest.mark.parametrize(
    "change",
    [
        lambda b: b["predictions"].pop(),
        lambda b: b["predictions"].append(dict(b["predictions"][0])),
        lambda b: b["predictions"][0].update(demand_kw=float("nan")),
        lambda b: b["predictions"][0].update(demand_kw=100_001.0),
        lambda b: b["predictions"][0].update(demand_kw=-1.0),
        lambda b: b.update(model_version="-bad start"),
        lambda b: b.update(team_id="extra field"),
    ],
)
def test_validate_rejects_bad_bundles(change) -> None:
    bundle = good_bundle()
    change(bundle)
    with pytest.raises(ValueError):
        submit.validate_bundle(bundle)


def test_make_bundle_with_trained_models(make_inputs) -> None:
    demand, forecasts = make_inputs()
    models, _ = fit_models(demand, forecasts)
    bundle, sources = submit.make_bundle(ORIGIN, "ridge-test", models, demand, forecasts)
    assert bundle["origin_time"] == "2026-11-09T12:00:00Z"
    assert len(bundle["predictions"]) == 10
    assert set(sources.values()) == {"model"}


def test_make_bundle_without_models_uses_fallback(make_inputs) -> None:
    bundle, sources = submit.make_bundle(ORIGIN, "fallback", {}, *make_inputs())
    assert len(bundle["predictions"]) == 10
    assert set(sources.values()) == {"fallback_week_lag"}


def test_file_name_has_no_colons() -> None:
    assert submit.file_name(ORIGIN) == NAME


def client_for(handler) -> httpx.Client:
    return httpx.Client(
        base_url="https://api.test", transport=httpx.MockTransport(handler)
    )


FAR = datetime.now(UTC) + timedelta(minutes=10)


@pytest.fixture(autouse=True)
def no_sleeping(monkeypatch) -> None:
    monkeypatch.setattr(submit.time, "sleep", lambda s: None)
    monkeypatch.setattr(collection.time, "sleep", lambda s: None)


def test_post_accepted_first_try() -> None:
    sent = []

    def handler(request):
        sent.append(request.content)
        return httpx.Response(201, json={"submission_id": "abc"})

    status, payload, errors = submit.post_bundle(client_for(handler), b'{"x": 1}', FAR)
    assert (status, payload["submission_id"], errors) == (201, "abc", [])
    assert sent == [b'{"x": 1}']


def test_post_retries_identical_body_after_errors() -> None:
    sent = []
    responses = iter(["timeout", 503, 200])

    def handler(request):
        sent.append(request.content)
        nxt = next(responses)
        if nxt == "timeout":
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(nxt, json={"duplicate": nxt == 200})

    status, payload, errors = submit.post_bundle(client_for(handler), b'{"x": 1}', FAR)
    assert status == 200 and payload["duplicate"] is True
    assert len(errors) == 2
    assert sent == [b'{"x": 1}'] * 3


def test_post_does_not_retry_conflict() -> None:
    sent = []

    def handler(request):
        sent.append(request.content)
        return httpx.Response(409, json={"error": {"code": "deadline_passed"}})

    status, payload, _ = submit.post_bundle(client_for(handler), b"{}", FAR)
    assert status == 409 and payload["error"]["code"] == "deadline_passed"
    assert len(sent) == 1


def test_post_stops_near_deadline() -> None:
    def handler(request):
        return httpx.Response(503, json={})

    close = datetime.now(UTC) + timedelta(seconds=35)
    status, _, errors = submit.post_bundle(client_for(handler), b"{}", close)
    assert status is None
    assert "deadline too close" in errors[-1]


class FakeAPI:
    def __init__(self, submission_open: bool = True) -> None:
        self.submission_open = submission_open
        self.posts: list[bytes] = []

    def handler(self, request):
        if request.url.path == "/v1/status":
            return httpx.Response(
                200,
                json={
                    "forecast_round": {
                        "origin_time": "2026-11-09T12:00:00.000Z",
                        "deadline": (
                            datetime.now(UTC) + timedelta(minutes=9)
                        ).isoformat(),
                        "submission_open": self.submission_open,
                    }
                },
            )
        if request.url.path == "/v1/predictions":
            self.posts.append(request.content)
            return httpx.Response(201, json={"submission_id": "s1", "duplicate": False})
        return httpx.Response(404)


@pytest.fixture
def env(tmp_path, monkeypatch, synthetic_data):
    """Point every file at tmp_path and the data/model loaders at synthetic data."""
    demand, forecasts = synthetic_data
    models, _ = fit_models(demand, forecasts)
    monkeypatch.setattr(submit, "SUBMISSIONS_DIR", tmp_path / "submissions")
    monkeypatch.setattr(submit, "DRY_RUN_DIR", tmp_path / "submissions" / "dry_run")
    monkeypatch.setattr(submit, "RECEIPTS_DIR", tmp_path / "receipts")
    monkeypatch.setattr(submit, "LOG_FILE", tmp_path / "log.jsonl")
    monkeypatch.setattr(submit, "load_credentials", lambda: ("KEY", "https://api.test"))
    monkeypatch.setattr(submit, "load_current", lambda: ("ridge-test", models, {}))
    monkeypatch.setattr(submit, "load_demand", lambda: demand)
    monkeypatch.setattr(submit, "load_forecasts", lambda: ForecastLoad(forecasts))
    return tmp_path


def log_lines(path):
    return [json.loads(line) for line in (path / "log.jsonl").read_text().splitlines()]


def run_with(api: FakeAPI, **kwargs) -> int:
    return submit.run(transport=httpx.MockTransport(api.handler), **kwargs)


def test_run_submits_and_saves_receipt(env) -> None:
    api = FakeAPI()
    assert run_with(api) == 0
    assert api.posts == [(env / "submissions" / NAME).read_bytes()]
    assert json.loads((env / "receipts" / NAME).read_text())["submission_id"] == "s1"
    assert log_lines(env)[-1]["outcome"] == "accepted"


def test_load_accepted_submission_history_excludes_unaccepted_bundles(env) -> None:
    assert run_with(FakeAPI()) == 0
    unaccepted = good_bundle()
    unaccepted["origin_time"] = "2026-11-09T13:00:00Z"
    unaccepted_path = env / "submissions" / submit.file_name(
        pd.Timestamp(unaccepted["origin_time"])
    )
    unaccepted_path.write_text(json.dumps(unaccepted), encoding="utf-8")

    history = submit.load_accepted_submission_history()

    assert len(history) == 1
    assert history[0]["origin_time"] == "2026-11-09T12:00:00Z"
    assert history[0]["submitted_at"] == log_lines(env)[-1]["logged_at"]
    accepted_bundle = json.loads((env / "submissions" / NAME).read_text())
    assert history[0]["predictions"] == accepted_bundle["predictions"]


def test_run_skips_when_window_closed(env) -> None:
    api = FakeAPI(submission_open=False)
    assert run_with(api) == 0
    assert api.posts == []
    assert log_lines(env)[-1]["reason"] == "window not open"


def test_run_skips_when_receipt_exists(env) -> None:
    (env / "receipts").mkdir()
    (env / "receipts" / NAME).write_text("{}")
    api = FakeAPI()
    assert run_with(api) == 0
    assert api.posts == []


def test_run_resends_saved_bundle_unchanged(env) -> None:
    (env / "submissions").mkdir()
    saved = b'{"model_version": "made by an earlier attempt"}'
    (env / "submissions" / NAME).write_bytes(saved)
    api = FakeAPI()
    assert run_with(api) == 0
    assert api.posts == [saved]


def test_dry_run_never_posts_and_is_not_reused(env) -> None:
    api = FakeAPI(submission_open=False)
    assert run_with(api, dry_run=True) == 0
    assert api.posts == []
    assert (env / "submissions" / "dry_run" / NAME).exists()
    assert not (env / "submissions" / NAME).exists()
