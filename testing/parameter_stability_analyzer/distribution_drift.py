# nimbus/testing/parameter_stability_analyzer/distribution_drift.py
from typing import Optional, List
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


class DistributionDriftAnalyzer:
    """
    Computes PSI, CSI (for binary / categorical) and JSD between a *baseline*
    sample and a *current* sample.
    """

    def __init__(
        self,
        baseline: pd.DataFrame,
        current: pd.DataFrame,
        date_col: Optional[str] = None,
        n_bins: int = 10,
        psi_threshold: float = 0.1,
        csi_threshold: float = 0.1,
        jsd_threshold: float = 0.1
    ):
        self.baseline = baseline.copy()
        self.current = current.copy()
        self.date_col = date_col
        self.n_bins = n_bins
        self.psi_threshold = psi_threshold
        self.csi_threshold = csi_threshold
        self.jsd_threshold = jsd_threshold

        if self.baseline.empty or self.current.empty:
            raise ValueError("baseline or current sample is empty.")
        if not set(self.baseline.columns).intersection(self.current.columns):
            raise ValueError("baseline and current have no shared columns.")

    # ------------------------------------------------------------------ #
    #  PSI – numeric
    # ------------------------------------------------------------------ #
    def psi(self, col: str, epsilon: float = 1e-6) -> float:
        b = self.baseline[col].dropna()
        c = self.current[col].dropna()
        quantiles = np.linspace(0, 1, self.n_bins + 1)
        cuts = np.unique(np.quantile(b, quantiles))

        b_bins = pd.cut(b, bins=cuts, include_lowest=True)
        c_bins = pd.cut(c, bins=cuts, include_lowest=True)

        b_perc = b_bins.value_counts(normalize=True).sort_index()
        c_perc = c_bins.value_counts(normalize=True).sort_index()

        c_perc = c_perc.reindex(b_perc.index, fill_value=0)
        b_perc = b_perc + epsilon
        c_perc = c_perc + epsilon

        psi = ((c_perc - b_perc) * np.log(c_perc / b_perc)).sum()
        return float(psi)

    # ------------------------------------------------------------------ #
    #  CSI – categorical / binary
    # ------------------------------------------------------------------ #
    def csi(self, col: str) -> float:
        b = self.baseline[col].astype("category")
        c = self.current[col].astype("category")
        levels = list(set(b.cat.categories) | set(c.cat.categories))
        b = b.cat.set_categories(levels)
        c = c.cat.set_categories(levels)

        b_perc = b.value_counts(normalize=True).sort_index().replace(0, 1e-6)
        c_perc = c.value_counts(normalize=True).sort_index().replace(0, 1e-6)

        csi = ((c_perc - b_perc) * np.log(c_perc / b_perc)).sum()
        return float(csi)

    # ------------------------------------------------------------------ #
    #  JSD – numeric OR categorical
    # ------------------------------------------------------------------ #
    def jsd(self, col: str) -> float:
        if self.baseline[col].dtype.kind in "biufc":
            q = np.linspace(0, 1, self.n_bins + 1)
            cuts = np.unique(np.quantile(self.baseline[col].dropna(), q))
            b_freq = pd.cut(self.baseline[col], cuts, include_lowest=True).value_counts(
                normalize=True)
            c_freq = pd.cut(self.current[col], cuts, include_lowest=True).value_counts(
                normalize=True)
        else:
            b_freq = self.baseline[col].value_counts(normalize=True)
            c_freq = self.current[col].value_counts(normalize=True)

        all_idx = b_freq.index.union(c_freq.index)
        p = b_freq.reindex(all_idx, fill_value=1e-6).to_numpy()
        q = c_freq.reindex(all_idx, fill_value=1e-6).to_numpy()

        return float(jensenshannon(p, q, base=2.0))

    # ------------------------------------------------------------------ #
    #  Set custom stability thresholds
    # ------------------------------------------------------------------ #
    def set_stability_thresholds(
        self,
        psi_threshold: Optional[float] = None,
        csi_threshold: Optional[float] = None,
        jsd_threshold: Optional[float] = None
    ):
        """
        Set custom stability thresholds for PSI, CSI, and JSD metrics.

        Parameters:
        -----------
        psi_threshold : float, optional
            Threshold for PSI (Population Stability Index). Default: 0.1
        csi_threshold : float, optional
            Threshold for CSI (Characteristic Stability Index). Default: 0.1
        jsd_threshold : float, optional
            Threshold for JSD (Jensen-Shannon Divergence). Default: 0.1

        Returns:
        --------
        self : DistributionDriftAnalyzer
            Returns self for method chaining.
        """
        if psi_threshold is not None:
            if psi_threshold < 0:
                raise ValueError("psi_threshold must be non-negative")
            self.psi_threshold = psi_threshold
        if csi_threshold is not None:
            if csi_threshold < 0:
                raise ValueError("csi_threshold must be non-negative")
            self.csi_threshold = csi_threshold
        if jsd_threshold is not None:
            if jsd_threshold < 0:
                raise ValueError("jsd_threshold must be non-negative")
            self.jsd_threshold = jsd_threshold
        return self

    # ------------------------------------------------------------------ #
    #  Drift Summary (PSI, CSI, JSD + Stability flag)
    # ------------------------------------------------------------------ #
    def drift_summary_all(
        self,
        features: List[str],
        psi_threshold: Optional[float] = None,
        csi_threshold: Optional[float] = None,
        jsd_threshold: Optional[float] = None
    ) -> pd.DataFrame:
        rows = []
        for f in features:
            try:
                psi_val = self.psi(
                    f) if self.baseline[f].dtype.kind in "biufc" else np.nan
            except Exception:
                psi_val = np.nan

            try:
                csi_val = self.csi(f) if not np.issubdtype(
                    self.baseline[f].dtype, np.number) else np.nan
            except Exception:
                csi_val = np.nan

            try:
                jsd_val = self.jsd(f)
            except Exception:
                jsd_val = np.nan

            # ---- Stability rules ---- #
            # Use provided thresholds if given, otherwise use instance variables
            psi_thr = psi_threshold if psi_threshold is not None else self.psi_threshold
            csi_thr = csi_threshold if csi_threshold is not None else self.csi_threshold
            jsd_thr = jsd_threshold if jsd_threshold is not None else self.jsd_threshold

            stability = "Stable"
            if (
                (not pd.isna(psi_val) and psi_val > psi_thr) or
                (not pd.isna(csi_val) and csi_val > csi_thr) or
                (not pd.isna(jsd_val) and jsd_val > jsd_thr)
            ):
                stability = "Unstable"

            rows.append({
                "Feature": f,
                "PSI": psi_val,
                "CSI": csi_val,
                "JSD": jsd_val,
                "Stability": stability
            })

        df = pd.DataFrame(rows)

        return df

    # ------------------------------------------------------------------ #
    #  Quick bar-plot helper  (no date_col used here)
    # ------------------------------------------------------------------ #

    def plot_categorical_drift(self, col: str):
        b_perc = self.baseline[col].value_counts(normalize=True).reset_index()
        b_perc.columns = [col, "baseline_pct"]
        c_perc = self.current[col].value_counts(normalize=True).reset_index()
        c_perc.columns = [col, "current_pct"]

        df = pd.merge(b_perc, c_perc, on=col, how="outer").fillna(0)
        df_melt = df.melt(id_vars=col, value_vars=["baseline_pct", "current_pct"],
                          var_name="Dataset", value_name="Percentage")

        fig = px.bar(df_melt, x=col, y="Percentage", color="Dataset", barmode="group",
                     title=f"Categorical Drift for '{col}'", text="Percentage")
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(yaxis_tickformat=".0%", template="plotly_white")
        return fig

    def plot_numeric_drift(self, feature: str, bins: int = 10):
        b_df = pd.DataFrame(
            {feature: self.baseline[feature], "Dataset": "Baseline"})
        c_df = pd.DataFrame(
            {feature: self.current[feature], "Dataset": "Current"})
        df = pd.concat([b_df, c_df], axis=0)

        fig = px.histogram(df, x=feature, color="Dataset", nbins=bins, barmode="overlay",
                           marginal="box", opacity=0.6,
                           title=f"Numeric Drift for '{feature}'")
        fig.update_layout(template="plotly_white")
        return fig
