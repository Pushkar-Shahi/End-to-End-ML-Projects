"""Reproducible candidate training, evaluation and optional MLflow registration."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
MODEL_NAME = "iris-classifier"
SEED = 42


def validate_rows(rows):
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] != len(FEATURES) or len(data) == 0:
        raise ValueError("Expected nonempty rows with exactly four measurements")
    if not np.isfinite(data).all() or (data <= 0).any():
        raise ValueError("Measurements must be finite and positive")
    return data


def reference_histograms(data):
    reference = {}
    for index, feature in enumerate(FEATURES):
        values = data[:, index]
        edges = np.unique(np.quantile(values, [0.2, 0.4, 0.6, 0.8]))
        counts = np.bincount(np.searchsorted(edges, values, side="right"),
                             minlength=len(edges) + 1)
        reference[feature] = {"edges": edges.tolist(), "counts": counts.tolist()}
    return reference


def train(output_dir, track=True, min_accuracy=0.85):
    iris = load_iris()
    X, y = validate_rows(iris.data), iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=SEED))
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {"accuracy": float(accuracy_score(y_test, predicted)),
               "macro_f1": float(f1_score(y_test, predicted, average="macro"))}
    if metrics["accuracy"] < min_accuracy:
        raise RuntimeError(f"Quality gate failed: {metrics['accuracy']:.3f} < {min_accuracy:.3f}")
    metadata = {"features": FEATURES, "classes": iris.target_names.tolist(), "seed": SEED,
                "train_rows": len(X_train), "test_rows": len(X_test), "metrics": metrics,
                "min_accuracy": min_accuracy, "reference": reference_histograms(X_train),
                "mlflow_run_id": None}
    if track:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        experiment_name = "iris-classification"
        if mlflow.get_experiment_by_name(experiment_name) is None:
            root = Path(os.getenv("MLFLOW_ARTIFACT_ROOT", "mlruns")).resolve()
            root.mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(experiment_name, artifact_location=root.as_uri())
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run() as run:
            mlflow.log_params({"seed": SEED, "test_fraction": 0.2,
                               "algorithm": "logistic_regression", "min_accuracy": min_accuracy})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, artifact_path="model",
                                     signature=infer_signature(X_train, model.predict(X_train)),
                                     registered_model_name=MODEL_NAME)
            metadata["mlflow_run_id"] = run.info.run_id
            mlflow.log_dict(metadata, "metadata.json")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        temp = Path(temporary)
        joblib.dump({"model": model, "metadata": metadata}, temp / "bundle.joblib")
        (temp / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (temp / "bundle.joblib").replace(output_dir / "bundle.joblib")
        (temp / "metadata.json").replace(output_dir / "metadata.json")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=os.getenv("ARTIFACT_DIR", "artifacts"))
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    args = parser.parse_args()
    if not 0 <= args.min_accuracy <= 1:
        parser.error("--min-accuracy must be between 0 and 1")
    print(json.dumps(train(args.output_dir, not args.no_mlflow, args.min_accuracy)["metrics"], indent=2))


if __name__ == "__main__":
    main()
