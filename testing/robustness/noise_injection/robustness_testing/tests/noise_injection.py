import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ..core.utils import evaluate, record_result

def gaussian_noise_test(self, features=None, metrics=["Accuracy"], std_multiplier=4):
    features = features or self.X.columns.tolist()
    original_scores_raw = evaluate(self.model, self.X, self.y, metrics)
    original_scores = {
        k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
        for k, v in original_scores_raw.items()
    }
    for col in features:
        X_temp = self.X.copy()
        noise = np.random.normal(0, std_multiplier * X_temp[col].std(), len(X_temp))
        X_temp[col] += noise
        perturbed_scores_raw = evaluate(self.model, X_temp, self.y, metrics)
        perturbed_scores = {
            k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
            for k, v in perturbed_scores_raw.items()
        }
        record_result(self.results, "Gaussian Noise Test", col, original_scores, perturbed_scores, metrics)

def gaussian_noise_regression_test(
    self, noise_fractions=[0.1, 0.2, 0.3, 0.4, 0.5],  metrics=None
):
    retrain = False
    X, y = self.X, self.y
    model = self.model

    y_pred_base = model.predict(X)
    base_mae = mean_absolute_error(y, y_pred_base)
    base_mse = mean_squared_error(y, y_pred_base)
    base_r2 = r2_score(y, y_pred_base)
    base_rmse = np.sqrt(mean_squared_error(y, y_pred_base))

    feature_std = np.std(X, axis=0)

    for frac in noise_fractions:
        X_noisy = X + np.random.normal(0, frac * feature_std, size=X.shape)

        if retrain:
            model_copy = clone(model)
            model_copy.fit(X_noisy, y)
            y_pred_noisy = model_copy.predict(X_noisy)
        else:
            y_pred_noisy = model.predict(X_noisy)

        perturbed_scores = {
            "MAE": round(mean_absolute_error(y, y_pred_noisy), 3),
            "MSE": round(mean_squared_error(y, y_pred_noisy), 3),
            "R2": round(r2_score(y, y_pred_noisy), 3),
            "RMSE" : round(np.sqrt(mean_squared_error(y, y_pred_noisy)), 3)
        }

        original_scores = {
            "MAE": round(base_mae, 3),
            "MSE": round(base_mse, 3),
            "R2": round(base_r2, 3),
            "RMSE" : round(base_rmse, 3)
        }

        # ✅ FILTER HERE
        if metrics is not None:
            metrics = set(metrics)
            original_scores = {k: v for k, v in original_scores.items() if k in metrics}
            perturbed_scores = {k: v for k, v in perturbed_scores.items() if k in metrics}

        record_result(
            self.results,
            "Gaussian Noise Regression Test",
            f"noise_frac_{frac}",
            original_scores,
            perturbed_scores,
            metrics=metrics,
        )
