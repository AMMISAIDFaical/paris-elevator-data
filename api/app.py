"""HTTP endpoints.

    uv run flask --app api.app run --port 8000

GET  /health                    liveness
GET  /models                    champion of each task (version, metrics)
GET  /predict/<task>/latest     score all equipment on the latest data (?identifiant=...)
POST /predict/<task>            score custom rows: {"instances": [{feature: value, ...}]}
"""

from __future__ import annotations

from flask import Flask, abort, jsonify, request

from api.service import InvalidInputError, NotReadyError, PredictionService
from paris_elev.ml import registry
from paris_elev.ml.tasks import TASKS, Task


def create_app(service: PredictionService | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    service = service or PredictionService()

    def get_task(name: str) -> Task:
        if name not in TASKS:
            abort(404, description=f"Unknown task '{name}'. Available: {', '.join(TASKS)}")
        return TASKS[name]

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/models")
    def models():
        return jsonify({name: registry.champion_info(task) for name, task in TASKS.items()})

    @app.get("/predict/<task_name>/latest")
    def predict_latest(task_name: str):
        task = get_task(task_name)
        return jsonify(service.predict_latest(task, request.args.get("identifiant")))

    @app.post("/predict/<task_name>")
    def predict(task_name: str):
        task = get_task(task_name)
        body = request.get_json()
        if not isinstance(body, dict):
            raise InvalidInputError("Body must be a JSON object with 'instances'")
        return jsonify(service.predict(task, body.get("instances")))

    @app.errorhandler(InvalidInputError)
    def invalid_input(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(NotReadyError)
    def not_ready(exc):
        return jsonify(error=str(exc)), 503

    for code in (400, 404, 405, 415):
        app.register_error_handler(
            code, lambda exc: (jsonify(error=exc.description), exc.code))

    return app
