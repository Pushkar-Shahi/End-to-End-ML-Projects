"""Local inference and monitoring service."""
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.monitor import drift_report
from src.train import validate_rows

Measurement = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Row = Annotated[list[Measurement], Field(min_length=4, max_length=4)]


class Batch(BaseModel):
    rows: Annotated[list[Row], Field(min_length=1, max_length=1000)]


def create_app(artifact_dir=None):
    artifact_dir = Path(artifact_dir or os.getenv("ARTIFACT_DIR", "artifacts"))
    counters = {"requests": 0, "rows": 0, "seconds": 0.0}
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = None
        path = artifact_dir / "bundle.joblib"
        if path.exists():
            app.state.bundle = joblib.load(path)
        yield

    app = FastAPI(title="Iris MLOps Demo", lifespan=lifespan)

    def bundle():
        if app.state.bundle is None:
            raise HTTPException(status_code=503, detail="Train the model and restart the API")
        return app.state.bundle

    @app.get("/health")
    def health():
        artifact = bundle()
        return {"status": "ready", "features": artifact["metadata"]["features"],
                "mlflow_run_id": artifact["metadata"]["mlflow_run_id"]}

    @app.post("/predict")
    def predict(batch: Batch):
        start = time.perf_counter()
        artifact = bundle()
        data = validate_rows(batch.rows)
        probabilities = artifact["model"].predict_proba(data)
        indexes = probabilities.argmax(axis=1)
        model_classes = artifact["model"].classes_
        names = artifact["metadata"]["classes"]
        results = [{"class": names[int(model_classes[index])],
                    "confidence": float(probs[index])}
                   for index, probs in zip(indexes, probabilities)]
        with lock:
            counters["requests"] += 1
            counters["rows"] += len(results)
            counters["seconds"] += time.perf_counter() - start
        return {"predictions": results}

    @app.post("/drift")
    def drift(batch: Batch):
        try:
            return drift_report(batch.rows, bundle()["metadata"]["reference"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        with lock:
            return (
                "# TYPE iris_prediction_requests_total counter\n"
                f"iris_prediction_requests_total {counters['requests']}\n"
                "# TYPE iris_prediction_rows_total counter\n"
                f"iris_prediction_rows_total {counters['rows']}\n"
                "# TYPE iris_prediction_duration_seconds_total counter\n"
                f"iris_prediction_duration_seconds_total {counters['seconds']}\n"
            )

    return app


app = create_app()
