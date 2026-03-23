import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency, entropy
from scipy.spatial.distance import jensenshannon
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# small epsilon for numerical stability
EPS = np.finfo(float).eps


# ---------- Drift Result Object ---------- #
class DriftResult:
    def __init__(self, table, fig):
        self.table = table   # pandas DataFrame
        self._fig = fig      # plotly figure

    def plot(self):
        """Show the drift plot."""
        self._fig.show()
    def get_fig(self):
        return self._fig


# ---------------- Drift Test Functions ---------------- #

def ks_test(train, test):
    """Kolmogorov-Smirnov test (numeric only)."""
    stat, p_value = ks_2samp(train, test)
    return p_value


def chi_square_test(train, test):
    """Chi-Square test for categorical variables."""
    contingency_table = pd.crosstab(train, test)
    chi2, p_value, _, _ = chi2_contingency(contingency_table)
    return p_value


def population_stability_index_numeric(train, test, bins=10):
    """PSI for numeric features (using bins)."""
    train_perc, _ = np.histogram(train, bins=bins)
    test_perc, _ = np.histogram(test, bins=bins)
    train_perc = train_perc / len(train)
    test_perc = test_perc / len(test)
    psi = np.sum((train_perc - test_perc) * np.log((train_perc + EPS) / (test_perc + EPS)))
    return psi


def population_stability_index_categorical(train, test):
    """PSI for categorical features."""
    train_counts = train.value_counts(normalize=True)
    test_counts = test.value_counts(normalize=True)
    all_categories = set(train_counts.index).union(set(test_counts.index))
    train_counts = train_counts.reindex(all_categories, fill_value=EPS)
    test_counts = test_counts.reindex(all_categories, fill_value=EPS)
    psi = np.sum((train_counts - test_counts) * np.log((train_counts + EPS) / (test_counts + EPS)))
    return psi


def jensen_shannon_divergence_numeric(train, test, bins=10):
    """Jensen-Shannon divergence for numeric features."""
    train_hist, _ = np.histogram(train, bins=bins, density=True)
    test_hist, _ = np.histogram(test, bins=bins, density=True)
    return jensenshannon(train_hist + EPS, test_hist + EPS)


def jensen_shannon_divergence_categorical(train, test):
    """Jensen-Shannon divergence for categorical features."""
    train_counts = train.value_counts(normalize=True)
    test_counts = test.value_counts(normalize=True)
    all_categories = set(train_counts.index).union(set(test_counts.index))
    train_counts = train_counts.reindex(all_categories, fill_value=EPS)
    test_counts = test_counts.reindex(all_categories, fill_value=EPS)
    return jensenshannon(train_counts, test_counts)


def kl_divergence_numeric(train, test, bins=10):
    """Kullback-Leibler divergence for numeric features."""
    train_hist, _ = np.histogram(train, bins=bins, density=True)
    test_hist, _ = np.histogram(test, bins=bins, density=True)
    train_hist = train_hist + EPS
    test_hist = test_hist + EPS
    train_hist /= train_hist.sum()
    test_hist /= test_hist.sum()
    return entropy(train_hist, test_hist)


def kl_divergence_categorical(train, test):
    """Kullback-Leibler divergence for categorical features."""
    train_counts = train.value_counts(normalize=True)
    test_counts = test.value_counts(normalize=True)
    all_categories = set(train_counts.index).union(set(test_counts.index))
    train_counts = train_counts.reindex(all_categories, fill_value=EPS)
    test_counts = test_counts.reindex(all_categories, fill_value=EPS)
    return entropy(train_counts, test_counts)


# ---------------- Main Detection Function ---------------- #

def detect_data_drift(
    train_df, 
    test_df, 
    feature, 
    method, 
    threshold=None
):
    """
    Detects drift for a single feature using the specified method.

    Parameters
    ----------
    train_df : pd.DataFrame
        Reference (training) dataset.
    test_df : pd.DataFrame
        Current/monitoring dataset.
    feature : str
        Feature/column name.
    method : str
        One of ["ks", "chi-square", "psi", "jsd", "kl"].
    thresholds : float or dict, optional
        If float -> used as threshold for this method only.
        If dict -> mapping of method names to thresholds.
        If None -> use defaults.

    Returns
    -------
    result : pd.DataFrame
        Drift detection result.
    fig : plotly.graph_objs.Figure
        Distribution comparison plot.
    """
    # default thresholds
    default_thresholds = {
        "ks": 0.05,
        "chi-square": 0.05,
        "psi": 0.2,
        "jsd": 0.1,
        "kl": 0.1
    }

    method = method.lower()

    # handle thresholds
    if threshold is None:
        threshold_value = default_thresholds[method]
    elif isinstance(threshold, float) or isinstance(threshold, int):
        threshold_value = float(threshold)
    elif isinstance(threshold, dict):
        threshold_value = threshold.get(method, default_thresholds[method])
    else:
        raise ValueError("thresholds must be None, float, or dict")

    # select feature values
    train_values = train_df[feature].dropna()
    test_values = test_df[feature].dropna()
    is_categorical = train_values.dtype == 'object' or train_values.dtype.name == 'category'

    # method logic
    if method == "ks":
        if is_categorical:
            raise ValueError("KS test works only for numeric variables.")
        score = ks_test(train_values, test_values)
        drift_detected = score < threshold_value

    elif method == "chi-square":
        if not is_categorical:
            raise ValueError("Chi-square test is for categorical variables.")
        score = chi_square_test(train_values, test_values)
        drift_detected = score < threshold_value

    elif method == "psi":
        if is_categorical:
            score = population_stability_index_categorical(train_values, test_values)
        else:
            score = population_stability_index_numeric(train_values, test_values)
        drift_detected = score > threshold_value

    elif method == "jsd":
        if is_categorical:
            score = jensen_shannon_divergence_categorical(train_values, test_values)
        else:
            score = jensen_shannon_divergence_numeric(train_values, test_values)
        drift_detected = score > threshold_value

    elif method == "kl":
        if is_categorical:
            score = kl_divergence_categorical(train_values, test_values)
        else:
            score = kl_divergence_numeric(train_values, test_values)
        drift_detected = score > threshold_value

    else:
        raise ValueError("Invalid method. Choose from: ks, chi-square, psi, jsd, kl")

    # result table
    table = pd.DataFrame({
        "Feature": [feature],
        "Method": [method.upper()],
        "Score": [round(float(score), 6)],
        "Threshold": [threshold_value],
        "Drift Detected": ["Yes" if drift_detected else "No"]
    })

    # plot distributions
    fig = plot_drift_distribution(train_df, test_df, feature, method.upper(), score)

    return DriftResult(table, fig)


# ---------------- Visualization ---------------- #

import plotly.graph_objects as go

def plot_drift_distribution(ref_df, cur_df, column, method_name, score):
    # Compute normalized counts
    ref_counts = ref_df[column].value_counts(normalize=True).reset_index()
    ref_counts.columns = [column, "percentage"]
    ref_counts = ref_counts.sort_values(by=column)

    cur_counts = cur_df[column].value_counts(normalize=True).reset_index()
    cur_counts.columns = [column, "percentage"]
    cur_counts = cur_counts.sort_values(by=column)

    # Create figure
    fig = go.Figure()

    # Add Reference bars
    fig.add_trace(go.Bar(
        x=ref_counts[column], 
        y=ref_counts["percentage"],
        name="Development",
        marker_color="#272D55",
        opacity=0.5
    ))

    # Add Monitoring bars
    fig.add_trace(go.Bar(
        x=cur_counts[column], 
        y=cur_counts["percentage"],
        name="Monitoring",
        marker_color="#7FA6F4",
        opacity=0.5
    ))

    # Add Reference line (connecting bar tops)
    fig.add_trace(go.Scatter(
        x=ref_counts[column], 
        y=ref_counts["percentage"],
        name="Development (line)",
        mode="lines",
        line=dict(color="#272D55", width=2)
    ))

    # Add Monitoring line (connecting bar tops)
    fig.add_trace(go.Scatter(
        x=cur_counts[column], 
        y=cur_counts["percentage"],
        name="Monitoring (line)",
        mode="lines",
        line=dict(color="#0F47B8", width=2)
    ))

    # Annotation for score
    fig.add_annotation(
        text=f"{method_name} = {score:.4f}",
        xref="paper", yref="paper", x=0.95, y=0.95,
        showarrow=False, font=dict(size=14, color="black")
    )

    # Layout updates
    fig.update_layout(
        barmode="overlay",   # overlay bars for comparison
        margin=dict(l=40, r=40, t=80, b=80),
        width=1000, height=500,
        title=f"Distribution Comparison: {column}"
    )

    return fig