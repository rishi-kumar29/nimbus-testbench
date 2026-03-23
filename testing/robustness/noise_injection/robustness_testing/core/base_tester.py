import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils import resample
import plotly.express as px

from ..tests.missing_data_simulation import missing_value_test
from ..tests.outlier_sensitivity import outlier_sensitivity_test
from ..tests.noise_injection import gaussian_noise_test
from ..tests.confidence_interval import confidence_interval_test
from ..tests.feature_removal import feature_removal_test
from ..tests.noise_injection import gaussian_noise_regression_test


from ..core.utils import evaluate, record_result
from ..visualizations.plot_utils import plot_impact

# Import test modules
# from Robustness_Testing.tests.missing_data_simulation import missing_value_test
# from Robustness_Testing.tests.outlier_sensitivity import outlier_sensitivity_test
# from Robustness_Testing.tests.noise_injection import gaussian_noise_test, gaussian_noise_regression_test
# from Robustness_Testing.tests.confidence_interval import confidence_interval_test
# from Robustness_Testing.tests.feature_removal import feature_removal_test

# from Robustness_Testing.core.utils import evaluate, record_result


class RobustnessTester:
    def __init__(self, model, X, y, task_type="classification"):
        self.model = model
        self.task_type = task_type
        self.results = []

        self.X = pd.DataFrame(X).copy()
        self.y = pd.Series(y).copy() if not isinstance(
            y, np.ndarray) else y.copy()

        self.fitted_model = model

    # Delegating test calls
    def missing_value_test(self, **kwargs):
        return missing_value_test(self, **kwargs)

    def outlier_sensitivity_test(self, **kwargs):
        return outlier_sensitivity_test(self, **kwargs)

    def gaussian_noise_test(self, **kwargs):
        return gaussian_noise_test(self, **kwargs)

    def confidence_interval_test(self, **kwargs):
        return confidence_interval_test(self, **kwargs)

    def feature_removal_test(self, **kwargs):
        return feature_removal_test(self, **kwargs)

    def gaussian_noise_regression_test(self, **kwargs):
        return gaussian_noise_regression_test(self, **kwargs)

    def run_selected_robustness_tests(self, test_types=None, features=None, metrics=None):
        # Default metrics based on task type
        if metrics is None:
            metrics = (
                ["Accuracy", "Precision", "Recall", "F1"]
                if self.task_type == "classification"
                else ["MAE", "MSE", "R2", "RMSE"]

            )

        test_map = {
            "Missing Value Test": self.missing_value_test,
            "Outlier Sensitivity Test": self.outlier_sensitivity_test,
            "Feature Removal Test": self.feature_removal_test,
            "Gaussian Noise Test": self.gaussian_noise_test,
            "Confidence Interval Test": self.confidence_interval_test,
            "Gaussian Noise Regression Test": self.gaussian_noise_regression_test,
        }

        if test_types is None:
            test_types = list(test_map.keys())

        for test in test_types:
            if test not in test_map:
                print(f"⚠️ Warning: Test '{test}' not recognized.")
                continue

            # gaussian_noise_regression_test does not accept metrics argument
            if test == "Gaussian Noise Regression Test":
                test_map[test](metrics=metrics)

            else:
                test_map[test](features=features, metrics=metrics)
        if self.task_type == "classification":
            # ✅ keep exact old behavior
            return self.get_results()
        elif self.task_type == "regression":
            grouped = {}
            for entry in self.results:
                test_name = entry.get("Test Type", "Unknown Test")
                feature = entry.get("Feature", "Unknown Feature")

                if test_name not in grouped:
                    grouped[test_name] = {}

                if feature not in grouped[test_name]:
                    grouped[test_name][feature] = {}

                grouped[test_name][feature][entry["Metric"]] = {
                    "Original": entry["Original Score"],
                    "Perturbed": entry["Perturbed Score"],
                    "Difference": entry["Difference"],
                }

            # ✅ Convert grouped dict into table
            return self.grouped_to_table(grouped)

    def grouped_to_table(self, grouped):

        rows = []

        for test_name, features in grouped.items():
            for feature, metrics in features.items():
                for metric_name, values in metrics.items():
                    rows.append({
                        "Test Type": test_name,
                        "Feature": feature,
                        "Metric": metric_name,
                        "Original": values.get("Original"),
                        "Perturbed": values.get("Perturbed"),
                        "Difference": values.get("Difference"),
                    })

        df = pd.DataFrame(rows)
        df = df.sort_values(["Test Type", "Feature", "Metric"])
        return df

    def get_results(self, test_type=None, metric=None):
        df = pd.DataFrame(self.results)
        if df.empty:
            print("No results available. Please run robustness tests first.")
            return df
        if test_type:
            df = df[df["Test Type"] == test_type]
        if metric:
            df = df[df["Metric"] == metric]
        return df

    def plot_impact(self, test_type=None, metric=None):
        df = self.get_results(test_type=test_type, metric=metric)
        if not df.empty:
            plot_impact(df, test_type, metric)
