import numpy as np
from sklearn.utils import resample
from sklearn.base import clone
from robustness_testing.core.utils import evaluate


# def confidence_interval_test(self, features=None, metrics=["Accuracy"], n_bootstraps=100, ci=0.95):
#     original_scores = evaluate(self.model, self.X, self.y, metrics)
#     for metric in metrics:
#         scores = []
#         for _ in range(n_bootstraps):
#             X_res, y_res = resample(self.X, self.y, replace=True)
#             model_clone = clone(self.model).fit(X_res, y_res)
#             score = evaluate(model_clone, X_res, y_res, [
#                              metric]).get(metric, np.nan)
#             scores.append(score)
#             # print(scores)
#         lower = np.percentile(scores, (1 - ci) / 2 * 100)
#         upper = np.percentile(scores, (1 + ci) / 2 * 100)
#         mean_score = np.mean(scores)
#         std_score = np.std(scores)
#         # self.results.append({
#         #     "Test Type": "Confidence Interval Test",
#         #     "Feature": "ALL",
#         #     "Metric": metric,
#         #     "Original Score": original_scores.get(metric, np.nan),
#         #     "Perturbed Score": mean_score,
#         #     "Difference": mean_score - original_scores.get(metric, np.nan),
#         #     "CI Lower": lower,
#         #     "CI Upper": upper,
#         #     "Std Dev": std_score
#         # 🔑 Store once (no recomputation)
#         original_score = original_scores.get(metric, np.nan)
#         difference = mean_score - original_score

#         self.results.append({
#             "Test Type": "Confidence Interval Test",
#             "Feature": "ALL",
#             "Metric": metric,
#             "Original Score": round(original_score, 3),
#             "Perturbed Score": round(mean_score, 3),
#             "Difference": round(difference, 3),
#             "CI Lower": round(lower, 3),
#             "CI Upper": round(upper, 3),
#             "Std Dev": round(std_score, 3)
#         })


import numpy as np
from sklearn.utils import resample
from robustness_testing.core.utils import evaluate


def confidence_interval_test(self,features=None,metrics=["Accuracy"],n_bootstraps=50,ci=0.95,random_state=42):
    rng = np.random.RandomState(random_state)

    # Original score on full TEST set
    original_scores = evaluate(self.model, self.X, self.y, metrics)

    n = len(self.X)

    for metric in metrics:
        scores = []

        for _ in range(n_bootstraps):
            # 🔹 Bootstrap TEST SET
            idx = rng.choice(n, size=n, replace=True)
            X_bs = self.X.iloc[idx]
            y_bs = self.y.iloc[idx]

            # 🔹 Predict using the already-trained model
            score = evaluate(self.model,X_bs,y_bs,[metric]).get(metric, np.nan)
            scores.append(score)

        scores = np.array(scores)
        
        lower = np.percentile(scores, (1 - ci) / 2 * 100)
        upper = np.percentile(scores, (1 + ci) / 2 * 100)

        mean_score = scores.mean()
        std_score = scores.std()

        original_score = original_scores.get(metric, np.nan)
        
        self.results.append({
            "Test Type": "Confidence Interval Test",
            "Feature": "ALL",
            "Metric": metric,
            "Original Score": round(original_score, 3),
            "Perturbed Score": round(mean_score, 3),
            "Difference": round(mean_score - original_score, 3),
            "CI Lower": round(lower, 3),
            "CI Upper": round(upper, 3),
            "Std Dev": round(std_score, 3)
        })

