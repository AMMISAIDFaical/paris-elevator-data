import pytest

import api.service as service_module
from api.app import create_app
from api.service import PredictionService
from paris_elev.ml.features import FEATURES


class FakeStore:
    def __init__(self, version="v1"):
        self.version = version

    def latest(self):
        return self.version and {"version": self.version, "last_seen_utc": "t"}


@pytest.fixture
def client(trained, hourly, monkeypatch):
    monkeypatch.setattr(service_module, "load_hourly_panel", lambda _store: hourly)
    return create_app(PredictionService(FakeStore(), trained[0])).test_client()


ROW = dict.fromkeys(FEATURES, 1)


def test_health_and_models(client, trained):
    assert client.get("/health").json == {"status": "ok"}
    models = client.get("/models").json
    assert models["status"]["model"] == trained[1]["status"].best_model


def test_predict(client):
    r = client.post("/predict/status", json={"instances": [ROW, ROW]})
    assert r.status_code == 200 and len(r.json["predictions"]) == 2
    assert 0 <= r.json["predictions"][0]["score"] <= 1


@pytest.mark.parametrize("body", [
    {}, [], {"instances": []}, {"instances": [1]}, {"instances": [{"is_down": 1}]},
    {"instances": [ROW | {"is_down": "yes"}]}, {"instances": [ROW | {"is_down": None}]},
])
def test_predict_rejects_bad_input(client, body):
    r = client.post("/predict/status", json=body)
    assert r.status_code == 400 and r.json["error"]


def test_predict_latest(client, hourly):
    status = client.get("/predict/status/latest").json
    assert status["count"] == 12
    scores = [p["score"] for p in status["predictions"]]
    assert scores == sorted(scores, reverse=True)

    working = (hourly[hourly["hour"] == hourly["hour"].max()]["is_down"] == 0).sum()
    assert client.get("/predict/onset/latest").json["count"] == working
    assert client.get("/predict/status/latest?identifiant=E3").json["count"] == 1


def test_unknown_task_is_404(client):
    r = client.get("/predict/nope/latest")
    assert r.status_code == 404 and "Available" in r.json["error"]


def test_not_ready_is_503(client, trained, tmp_path):
    no_data = create_app(PredictionService(FakeStore(None), trained[0])).test_client()
    assert no_data.get("/predict/status/latest").status_code == 503
    no_model = create_app(
        PredictionService(FakeStore(), f"sqlite:///{tmp_path / 'empty.db'}")).test_client()
    assert no_model.get("/predict/status/latest").status_code == 503
