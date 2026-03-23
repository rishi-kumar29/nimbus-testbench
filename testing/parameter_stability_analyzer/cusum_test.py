# cusum_test.py

import numpy as np
import pandas as pd
from sklearn.base import clone
from typing import List, Dict, Any, Optional
from IPython.display import display, HTML


class CUSUMTestAnalyzer:
    """
    CUSUM Residual Test with auto-detection of model type.
    Works for regression, classification, and time series models.

    Usage:
        cusum = CUSUMTestAnalyzer(model, target_col, feature_cols)
        cusum_results = cusum.run_cusum_tests(windows)
        cusum.display_results()
    """

    def __init__(self, model, target_col: str, feature_cols: List[str]):
        self.model = model
        self.target_col = target_col
        self.feature_cols = feature_cols
        self.results_df: Optional[pd.DataFrame] = None

    def _detect_task(self, model, y: pd.Series) -> str:
        """Detect task type automatically."""
        if hasattr(model, "predict_proba"):
            return "classification"
        elif np.issubdtype(y.dtype, np.number):
            # heuristic: classification usually has few unique values
            if y.nunique() <= 10 and set(y.unique()).issubset({0, 1}):
                return "classification"
            else:
                return "regression"
        else:
            return "timeseries"

    def _get_residuals(self, model, X, y, task: str):
        """Compute residuals/errors based on detected task type."""
        if task == "regression":
            y_pred = model.predict(X)
            return y - y_pred

        elif task == "classification":
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X)[:, 1]
                return y - y_pred_proba
            else:
                y_pred = model.predict(X)
                return (y - y_pred).astype(float)

        elif task == "timeseries":
            # statsmodels ARIMA-like
            try:
                y_pred = model.predict(start=0, end=len(y)-1)
            except:
                y_pred = model.forecast(len(y))
            return y.values - np.array(y_pred)

        else:
            raise ValueError("Unsupported task type")

    def cusum_test(self, window1: pd.DataFrame, window2: pd.DataFrame) -> Dict[str, Any]:
        """Run CUSUM test between two consecutive windows."""
        X1, y1 = window1[self.feature_cols], window1[self.target_col]
        X2, y2 = window2[self.feature_cols], window2[self.target_col]

        task = self._detect_task(self.model, y1)

        # Fit model on combined dataset
        try:
            model = clone(self.model).fit(
                pd.concat([X1, X2]), pd.concat([y1, y2]))
        except:
            # for ARIMA/time-series (pre-fitted models)
            model = self.model

        res1 = self._get_residuals(model, X1, y1, task)
        res2 = self._get_residuals(model, X2, y2, task)
        residuals = np.concatenate([res1, res2])
        n = len(residuals)

        # Standardize
        mean, std = np.mean(residuals), np.std(residuals, ddof=1)
        z = (residuals - mean) / (std if std > 0 else 1)

        # CUSUM path
        cusum = np.cumsum(z)

        # Statistic
        test_stat = np.max(np.abs(cusum)) / np.sqrt(n)
        crit_val = 1.36  # ~95% bound
        flag = "Break" if test_stat > crit_val else "No Break"

        return {
            "test_stat": test_stat,
            "crit_val": crit_val,
            "flag": flag
        }

    def run_cusum_tests(self, windows: List[pd.DataFrame]) -> pd.DataFrame:
        results = []
        for i in range(len(windows) - 1):
            res = self.cusum_test(windows[i], windows[i + 1])
            res["window_pair"] = f"{i+1} vs {i+2}"
            results.append(res)

        self.results_df = pd.DataFrame(results)
        return self.results_df

    def display_results(self, float_format: str = "{:.4f}"):
        if self.results_df is None or self.results_df.empty:
            print("No CUSUM test results available. Run run_cusum_tests() first.")
            return

        styled = self.results_df.style
        numeric_cols = self.results_df.select_dtypes(
            include=[np.number]).columns.tolist()
        fmt_map = {c: float_format for c in numeric_cols}
        styled = styled.format(fmt_map)

        styled = styled.set_table_attributes("style='border:1px solid black; border-collapse:collapse;'") \
                       .set_table_styles([
                           {"selector": "th", "props": [
                               ("border", "1px solid black"), ("padding", "4px")]},
                           {"selector": "td", "props": [
                               ("border", "1px solid black"), ("padding", "4px")]}
                       ]).hide(axis='index')

        display(HTML("<h4> CUSUM Test Results  </h4>"))
        display(styled)
