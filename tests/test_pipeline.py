import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from sklearn.datasets import load_iris

from src.api import create_app
from src.monitor import drift_report
from src.train import train, validate_rows


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.metadata = train(cls.tmp.name, track=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reproducible_metrics(self):
        with tempfile.TemporaryDirectory() as output:
            self.assertEqual(self.metadata["metrics"], train(output, track=False)["metrics"])
        self.assertGreaterEqual(self.metadata["metrics"]["accuracy"], 0.85)

    def test_quality_gate(self):
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaises(RuntimeError):
                train(output, track=False, min_accuracy=1.1)
            self.assertFalse((Path(output) / "bundle.joblib").exists())

    def test_malformed_rows(self):
        for rows in ([[1, 2]], [[1, 2, 3, float("nan")]], [[1, 2, 3, -1]]):
            with self.assertRaises(ValueError):
                validate_rows(rows)

    def test_drift(self):
        baseline = self.metadata["reference"]
        normal = load_iris().data
        self.assertFalse(drift_report(normal, baseline)["flagged"])
        self.assertTrue(drift_report(normal + 20, baseline)["flagged"])

    def test_serving_and_metrics(self):
        with TestClient(create_app(self.tmp.name)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/predict", json={"rows": [[5.1, 3.5, 1.4, 0.2]]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["predictions"][0]["class"], "setosa")
            self.assertIn("iris_prediction_requests_total 1", client.get("/metrics").text)
            self.assertEqual(client.post("/predict", json={"rows": [[1, 2]]}).status_code, 422)
            self.assertEqual(client.post("/drift", json={"rows": [[1, 2, 3, 4]]}).status_code, 422)

    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as output:
            with TestClient(create_app(output)) as client:
                self.assertEqual(client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main()
