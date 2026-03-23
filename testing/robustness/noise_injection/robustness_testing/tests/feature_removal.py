from sklearn.base import clone
from robustness_testing.core.utils import evaluate, record_result
import numpy as np

def feature_removal_test(self, features=None, metrics=["Accuracy"]):
    features = features if features is not None else self.X.columns.tolist()
    original_scores_raw = evaluate(self.model, self.X, self.y, metrics)
    original_scores = {
        k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
        for k, v in original_scores_raw.items()
    }
    for feature in features:
        X_mod = self.X.drop(columns=[feature])
        if X_mod.shape[1] == 0:
            print(f"Skipping '{feature}' - no features left after removal.")
            continue
        model_copy = clone(self.model).fit(X_mod, self.y)
        perturbed_scores_raw = evaluate(model_copy, X_mod, self.y, metrics)
        perturbed_scores = {
            k: round(v, 3) if isinstance(v, (int, float, np.floating)) else v
            for k, v in perturbed_scores_raw.items()
        }
        record_result(self.results, "Feature Removal Test",
                      feature, original_scores, perturbed_scores, metrics)
