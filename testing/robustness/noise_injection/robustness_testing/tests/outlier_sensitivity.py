import numpy as np
from ..core.utils import evaluate, record_result

def outlier_sensitivity_test(self, features=None, metrics=["Accuracy"], multiplier=15):
    features = features or self.X.columns.tolist()
    original_scores_raw = evaluate(self.model, self.X, self.y, metrics)

    original_scores = {
        k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
        for k, v in original_scores_raw.items()
    }
    for col in features:
        X_temp = self.X.copy()
        outlier_mask = np.random.rand(len(X_temp)) < 0.3
        X_temp.loc[outlier_mask, col] += multiplier * X_temp[col].std() * np.random.choice([-1,1], size=outlier_mask.sum())
        perturbed_scores_raw = evaluate(self.model, X_temp, self.y, metrics)
        perturbed_scores = {
            k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
            for k, v in perturbed_scores_raw.items()
        }   
        record_result(self.results, "Outlier Sensitivity Test", col, original_scores, perturbed_scores, metrics)
