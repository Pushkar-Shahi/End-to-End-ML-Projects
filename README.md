# End-to-End MLOps: Iris Classifier

An educational, CPU-only MLOps reference project that trains a small classification model, evaluates it on held-out data, tracks experiments and registers a candidate in MLflow, packages it into an inference API, and checks input drift. Everything runs locally; no API key or paid cloud service is required. This is an AI-assisted portfolio project, not a production deployment.

## Architecture

```mermaid
flowchart LR
  A[Scikit-learn Iris data] --> B[Validate and split]
  B --> C[Train pipeline]
  C --> D[Held-out evaluation]
  D --> E[MLflow tracking and candidate registry]
  D --> F[Local model bundle and reference distribution]
  F --> G[FastAPI inference]
  G --> H[Request counters and latency]
  F --> I[Batch input drift report]
  G --> I
```

## Quickstart (Python 3.12)

```bash
git clone https://github.com/Pushkar-Shahi/End-to-End-ML-Projects.git
cd End-to-End-ML-Projects
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Training uses a deterministic stratified 80/20 split of the built-in Iris dataset. Accuracy and macro F1 are logged to MLflow and saved in artifacts/metadata.json; no metric is claimed without running the code. The model and reference histograms are saved as a local bundle. MLflow stores runs and registered candidate versions in a local SQLite database. To inspect them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

The registry records candidates; serving deliberately uses the locally evaluated artifact, not automatically the latest registry version. To promote a registered version, evaluate and export that exact version along with its matching reference metadata before deployment. A failed quality gate prevents replacing local artifacts or logging a candidate.

For the core pipeline without MLflow, run `python -m src.train --no-mlflow`. This is useful for lightweight tests; it does not register a model.

## Try the API

Open http://127.0.0.1:8000/docs or use:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"rows":[[5.1,3.5,1.4,0.2]]}'
curl http://127.0.0.1:8000/metrics
```

Each row is four measurements in centimeters: sepal length, sepal width, petal length, petal width. Requests are validated and limited to 1,000 rows. Predictions include class and confidence (model probability, not calibrated certainty).

POST /drift accepts the same JSON shape with at least 20 rows. It compares binned input distributions against training data using population stability index (PSI), flagging features at PSI >= 0.2. This heuristic is not evidence of model degradation; evaluate against new labels before retraining.

## Docker

```bash
docker compose run --rm train
docker compose up api
```

Compose persists artifacts and the tracking database in a local named volume. The API listens on localhost:8000. Restart it after training a replacement bundle.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests exercise data validation, quality gates, reproducibility, the saved bundle, request validation, prediction, metrics and drift. CI runs these tests and a training smoke run.

## Design trade-offs

- Iris is a deliberately small educational dataset, not industrial data or a benchmark for real-world readiness.
- Logistic regression with standardization is interpretable and deterministic. Evaluation covers one holdout only, not cross-validation or production performance.
- MLflow is local; no remote registry, Kubernetes, model rollout service or external monitoring stack is implemented.
- Metrics are process-local and reset on restart. Drift is manually submitted in batches; no alerting, scheduled retraining or persistence.
- Only load locally trusted model bundles: joblib deserialization is unsafe for untrusted input. Do not expose this demo publicly without authentication and rate limiting.
- Dependencies are bounded/pinned; a fully hashed lockfile and production hardening remain follow-up work.

## Interview walkthrough

Explain the training-only preprocessing fit, the held-out gate, the run-to-candidate registry link, serving readiness, PSI caveats, and how you would replace the local artifact with a versioned deployment pipeline.
