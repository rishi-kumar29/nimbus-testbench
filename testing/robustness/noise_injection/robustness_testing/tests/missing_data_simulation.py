import numpy as np

from robustness_testing.core.utils import evaluate, record_result


def missing_value_test(self, features=None, metrics=["Accuracy"], missing_frac=0.3, random_state=42):
    rng = np.random.RandomState(random_state)
    features = features or self.X.columns.tolist()
    original_scores_raw = evaluate(self.model, self.X, self.y, metrics)
    original_scores = {
        k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
        for k, v in original_scores_raw.items()
    }
    for col in features:
        X_temp = self.X.copy()
        nan_idx = rng.choice(X_temp.index, size=int(
            missing_frac * len(X_temp)), replace=False)
        X_temp.loc[nan_idx, col] = np.nan
        X_temp[col] = X_temp[col].fillna(
            X_temp[col].mean() + np.random.choice([-3, 3])*X_temp[col].std())
        perturbed_scores_raw = evaluate(self.model, X_temp, self.y, metrics)
        perturbed_scores = {
            k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
            for k, v in perturbed_scores_raw.items()
        }
        record_result(self.results, "Missing Value Test", col,
                      original_scores, perturbed_scores, metrics)
