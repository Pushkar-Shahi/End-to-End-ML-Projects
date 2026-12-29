"""Input-distribution monitoring using smoothed population stability index."""
import numpy as np

from src.train import FEATURES, validate_rows


def drift_report(rows, reference, threshold=0.2):
    data = validate_rows(rows)
    if len(data) < 20:
        raise ValueError("At least 20 observations are required for a drift check")
    results = {}
    for index, feature in enumerate(FEATURES):
        baseline = reference[feature]
        edges = np.asarray(baseline["edges"])
        expected = np.asarray(baseline["counts"], dtype=float) + 0.5
        actual = np.bincount(np.searchsorted(edges, data[:, index], side="right"),
                             minlength=len(edges) + 1).astype(float) + 0.5
        p, q = expected / expected.sum(), actual / actual.sum()
        psi = float(np.sum((q - p) * np.log(q / p)))
        results[feature] = {"psi": psi, "flagged": psi >= threshold}
    return {"rows": len(data), "threshold": threshold,
            "flagged": any(item["flagged"] for item in results.values()), "features": results}
