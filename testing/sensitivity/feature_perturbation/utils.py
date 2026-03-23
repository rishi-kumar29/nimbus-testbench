import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import breaks_cusumolsresid


def perturb_feature(X, feature, method='percentage', magnitude=0.05, categorical_threshold=10):
    X_up, X_down = X.copy(), X.copy()
    series = X[feature]
    is_categorical = series.nunique() <= categorical_threshold or series.dtype == 'object'

    if is_categorical:
        unique_vals = series.dropna().unique()
        if len(unique_vals) < 2:
            return X, X  # No perturbation possible

        def flip(val): return np.random.choice(
            [v for v in unique_vals if v != val])
        X_up[feature] = series.apply(flip)
        X_down[feature] = series.apply(flip)
    else:
        if method == 'percentage':
            delta = series * magnitude
        elif method == 'std':
            delta = magnitude * series.std()
        elif method == 'variance':
            delta = magnitude * (series.max() - series.min())
        else:
            raise ValueError(f"Unknown perturbation method: {method}")

        X_up[feature] += delta
        X_down[feature] -= delta

    return X_up, X_down


def compute_sensitivity_score(baseline_preds, preds_up, preds_down):
    """
    Computes sensitivity score as the higher of mean absolute changes from baseline.
    Returns both the score and delta array for further analysis.
    """
    delta_up = np.abs(preds_up - baseline_preds)
    delta_down = np.abs(preds_down - baseline_preds)
    delta1 = max(delta_up.mean(), delta_down.mean())
    delta = delta_down if delta_down.mean() > delta_up.mean() else delta_up
    return delta1, delta
