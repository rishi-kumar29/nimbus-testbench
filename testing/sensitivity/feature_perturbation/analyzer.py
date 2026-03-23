import pandas as pd
import numpy as np
from IPython.display import display
from .data_loader import load_dataset
from .utils import perturb_feature, compute_sensitivity_score
from .plotting import plot_sensitivity


def bootstrap_CI(data, n_bootstrap=1000, ci=95, random_state=None):
    """
    Compute bootstrap confidence interval for the mean of the input data.
    """
    rng = np.random.default_rng(random_state)
    boot_means = []
    data = np.array(data)
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_means.append(np.mean(sample))
    lower = np.percentile(boot_means, (100 - ci) / 2)
    upper = np.percentile(boot_means, 100 - (100 - ci) / 2)
    return [round(lower, 6), round(upper, 6)]


class FeatureSensitivityAnalyzer:
    def __init__(self, model, data, target_column=None):
        self.model = model
        self.df, self.features = load_dataset(data)

    def analyze(self, features=None, perturbation_method='percentage', perturbation_magnitude=0.1,
                aggregation_method='mean', sensitivity_threshold=None, volatility_threshold=None,
                bootstrap_n=1000, ci=95, random_state=None, display_table=True):
        # Determine which features to test, but always pass the full training feature set
        features_to_test = features or self.features
        X_full = self.df[self.features].copy()
        baseline_preds = self.model(X_full)

        results = []
        detailed_deltas = []

        for feature in features_to_test:
            # Perturb a single feature while keeping the full feature matrix shape for the model
            X_up, X_down = perturb_feature(
                X_full, feature, perturbation_method, perturbation_magnitude)
            preds_up = self.model(X_up)
            preds_down = self.model(X_down)

            sensitivity_score, deltas = compute_sensitivity_score(
                baseline_preds, preds_up, preds_down)
            volatility = X_full[feature].std()

            # Optional thresholding
            sensitivity_cut = np.percentile(deltas, 75)
            # print(sensitivity_cut)
            volatility_cut = volatility_threshold or np.percentile(
                X_full.std(), 50)

            flag_sensitive = sensitivity_score > sensitivity_cut
            flag_over_reliance = flag_sensitive and volatility > volatility_cut

            # Compute bootstrap CI for mean delta
            ci_val = bootstrap_CI(
                deltas, n_bootstrap=bootstrap_n, ci=ci, random_state=random_state)
            ci_str = f"[{ci_val[0]:.6f}, {ci_val[1]:.6f}]"

            results.append({
                'Feature': feature,
                'Sensitivity_Score': round(sensitivity_score, 6),
                'Volatility': round(volatility, 6),
                'Sensitivity_Flag': 'Sensitive' if flag_sensitive else 'Not-Sensitive',
                'Over_Reliance': flag_over_reliance,
                'Confidence_Interval (CI)': ci_str
            })

            detailed_deltas.append(
                pd.DataFrame({'Feature': feature, 'Delta': deltas})
            )

        summary = pd.DataFrame(results).sort_values(
            'Sensitivity_Score', ascending=False)
        details = pd.concat(detailed_deltas, ignore_index=True)

        if display_table:
            # print("\n📊 Feature Sensitivity Summary:\n")
            display(
                summary.style
                .hide(axis='index')
                .set_properties(**{'text-align': 'center'})
                .set_table_styles([{'selector': 'th', 'props': [('text-align', 'center')]}])
            )

        return {
            'summary': summary,
            'details': details
        }

    def visualize(self, summary_df, details_df, interactive=False):
        return plot_sensitivity(summary_df, details_df, interactive)

