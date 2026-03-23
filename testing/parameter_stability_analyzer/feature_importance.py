# feature_importance.py

from typing import List, Optional, Any, Dict
import pandas as pd
import numpy as np
from sklearn.base import clone
import plotly.express as px


class FeatureImportanceAnalyzer:
    """
    Compute and visualize feature importances across rolling windows for
    tree-based classification models.

    Usage:
        analyzer = FeatureImportanceAnalyzer(trainer, model, feature_cols)
        importance_df = analyzer.compute_importances_over_windows(data, target_col)
        fig = analyzer.plot_importance_paths(importance_df)
    """

    def __init__(self, trainer, model, feature_cols: List[str]):
        """
        Parameters
        ----------
        trainer : object
            RollingWindowTrainer-like object that implements partition_windows(data)
            and exposes attribute `date_col` (may be None).
        model : estimator
            Unfitted tree-based classifier which provides feature_importances_ after fit.
        feature_cols : List[str]
            Ordered list of feature column names to evaluate.
        """
        self.trainer = trainer
        self.model = model
        self.feature_cols = list(feature_cols)

    @staticmethod
    def _is_tree_based_classifier(model) -> bool:
        """
        Heuristic to check whether model is likely a tree-based classifier.
        (Class-name checks + estimator type if present.)
        """
        if model is None:
            return False
        est_type = getattr(model, "_estimator_type", None)
        if est_type is not None and est_type != "classifier":
            return False
        name = model.__class__.__name__.lower()
        if any(k in name for k in ("forest", "decisiontree", "xgb", "xgboost", "lgbm", "lightgbm", "gradientboosting", "catboost")):
            return True
        return True  # permissive fallback; we'll assert feature_importances_ after fit

    def compute_importances_over_windows(
        self,
        data: pd.DataFrame,
        target_col: str,
    ) -> pd.DataFrame:
        """
        Compute feature importances per rolling window using trainer.partition_windows(data).

        Returns
        -------
        results_df : pd.DataFrame
            Columns:
              - window_index, start, end
              - importance_<feature> for each feature in self.feature_cols
              - abs_change_importance : element-wise absolute change vs previous window (list or float)
        """
        if not isinstance(data, pd.DataFrame):
            raise ValueError("`data` must be a pandas DataFrame.")
        if not hasattr(self.trainer, "partition_windows"):
            raise ValueError(
                "`trainer` must provide a partition_windows(data) method.")

        windows = self.trainer.partition_windows(data)
        if not windows:
            raise ValueError("Trainer.partition_windows returned no windows.")

        records: List[Dict[str, Any]] = []
        for idx, window in enumerate(windows):
            # check feature presence
            missing = [c for c in self.feature_cols if c not in window.columns]
            if missing:
                raise ValueError(
                    f"Window {idx} missing required feature columns: {missing}")

            X_window = window[self.feature_cols].select_dtypes(include=[
                                                               np.number])
            y_window = window[target_col]

            if X_window.empty:
                raise ValueError(
                    f"Window {idx} has no numeric features after select_dtypes.")

            # fit clone of model
            model_clone = clone(self.model)
            model_clone.fit(X_window.values, y_window.values)

            if not hasattr(model_clone, "feature_importances_"):
                raise AttributeError(
                    f"Model {model_clone.__class__.__name__} does not expose `feature_importances_`. "
                    "Use a tree-based classifier or use permutation/SHAP importances instead."
                )

            fi = np.array(model_clone.feature_importances_, dtype=float)

            # Defensive alignment
            if fi.shape[0] != len(X_window.columns):
                fi = np.resize(fi, len(self.feature_cols))

            start_val = (
                window[self.trainer.date_col].min()
                if getattr(self.trainer, "date_col", None) and self.trainer.date_col in window.columns
                else window.index.min()
            )
            end_val = (
                window[self.trainer.date_col].max()
                if getattr(self.trainer, "date_col", None) and self.trainer.date_col in window.columns
                else window.index.max()
            )

            rec = {"window_index": idx + 1, "start": start_val, "end": end_val}
            for f_name, importance in zip(X_window.columns.tolist(), fi):
                rec[f"importance_{f_name}"] = float(importance)

            records.append(rec)

        results_df = pd.DataFrame(records).sort_values(
            "window_index").reset_index(drop=True)

        # compute elementwise absolute change vs previous window
        importance_cols = [
            c for c in results_df.columns if c.startswith("importance_")]
        abs_changes = []
        for i in range(len(results_df)):
            if i == 0:
                abs_changes.append(None)
            else:
                prev = results_df.loc[i - 1,
                                      importance_cols].values.astype(float)
                curr = results_df.loc[i, importance_cols].values.astype(float)
                diff = np.abs(curr - prev)
                abs_changes.append(diff.tolist() if len(
                    diff) > 1 else float(diff[0]))

        results_df["abs_change_importance"] = abs_changes
        return results_df

    def plot_importance_paths(
        self,
        importance_df: pd.DataFrame,
        title: Optional[str] = None,
        width: int = 1000,
        height: int = 450,
    ):
        """
        Interactive plotly line chart of importance trajectories.
        Returns a plotly Figure.
        """
        if importance_df is None or importance_df.empty:
            raise ValueError(
                "importance_df is empty. Run compute_importances_over_windows first.")

        importance_cols = [
            c for c in importance_df.columns if c.startswith("importance_")]
        if not importance_cols:
            raise ValueError("No importance_ columns found in importanc e_df.")

        dfm = importance_df.melt(id_vars=["window_index", "start", "end"], value_vars=importance_cols,
                                 var_name="feature", value_name="importance")
        dfm["feature"] = dfm["feature"].str.replace(
            "^importance_", "", regex=True)

        fig = px.line(dfm, x="window_index", y="importance", color="feature", markers=True,
                      title=title or "Feature Importance Paths Over Rolling Windows",
                      width=width, height=height)
        fig.update_layout(xaxis=dict(tickmode="linear"),
                          template="plotly_white", yaxis_title="Feature importance")
        return fig

    def analyze_model_feature_importance(
        self,
        data: pd.DataFrame,
        target_col: str,
    ) -> pd.DataFrame:
        """
        Main wrapper: checks model type and runs feature importance analysis if appropriate.
        Returns the importance DataFrame.
        """
        if not self._is_tree_based_classifier(self.model):
            raise TypeError(
                f"Provided model {self.model.__class__.__name__} does not appear to be a tree-based classifier.")

        importance_df = self.compute_importances_over_windows(
            data=data, target_col=target_col)
        return importance_df

    def analyze_model_feature_importance(
        self,
        data: pd.DataFrame,
        target_col: str,
        plot: bool = True
    ) -> pd.DataFrame:
        """
        Main wrapper: checks model type, computes feature importances, and optionally plots them.
        Returns the importance DataFrame.
        """
        if not self._is_tree_based_classifier(self.model):
            raise TypeError(
                f"Provided model {self.model.__class__.__name__} does not appear to be a tree-based classifier.")

        # Compute importance table
        importance_df = self.compute_importances_over_windows(
            data=data, target_col=target_col)

        # Plot all features in one line chart
        if plot:
            fig = self.plot_importance_paths(
                importance_df,
                title="Feature Importance Across Rolling Windows"
            )
            fig.show()

        return importance_df
