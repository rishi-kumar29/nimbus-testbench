import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.metrics import compute_metric


def evaluate(model, X, y, metrics):
    """Evaluate a model on given data for a list of metrics."""
    y_pred = model.predict(X)
    y_proba = None

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X)[:, 1] if len(
                model.classes_) > 1 else None
        except Exception as e:
            print(f"Could not get predict_proba: {str(e)}")

    results = {}
    for metric in metrics:
        results[metric] = compute_metric(metric, y, y_pred, y_proba)
    return results


def record_result(results_list, test_name, feature, original_scores, perturbed_scores, metrics=None):
    """Store a test result entry."""

    # If metrics not provided → use all keys in original_scores
    if metrics is None:
        metrics = original_scores.keys()

    for metric in metrics:
        if metric not in original_scores:
            continue

        orig_score = original_scores.get(metric, np.nan)
        perturb_score = perturbed_scores.get(metric, np.nan)

        results_list.append({
            "Test Type": test_name,
            "Feature": feature,
            "Metric": metric,
            "Original Score": orig_score,
            "Perturbed Score": perturb_score,
            "Difference": perturb_score - orig_score
        })
