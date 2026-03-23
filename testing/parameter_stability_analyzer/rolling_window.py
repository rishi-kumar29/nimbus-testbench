import pandas as pd
import numpy as np
from sklearn.base import clone
from dateutil.relativedelta import relativedelta
from scipy.spatial.distance import jensenshannon
import warnings


class RollingWindowTrainer:
    def __init__(self, date_col=None, window_size='3M', step_size='1M', custom_model=None):
        self.date_col = date_col
        self.window_size = window_size
        self.step_size = step_size
        self.custom_model = custom_model

    def partition_windows(self, data):
        data_sorted = data.copy()

        if self.date_col and self.date_col in data_sorted.columns:
            data_sorted[self.date_col] = pd.to_datetime(
                data_sorted[self.date_col], errors='coerce')
            data_sorted = data_sorted.dropna(subset=[self.date_col]).sort_values(
                by=self.date_col).reset_index(drop=True)

            windows = []
            start_date = data_sorted[self.date_col].min()
            max_date = data_sorted[self.date_col].max()

            while start_date <= max_date:
                if 'M' in self.window_size:
                    end_date = start_date + \
                        relativedelta(months=int(self.window_size.strip('M')))
                elif 'Y' in self.window_size:
                    end_date = start_date + \
                        relativedelta(years=int(self.window_size.strip('Y')))
                elif 'D' in self.window_size:
                    end_date = start_date + \
                        pd.Timedelta(days=int(self.window_size.strip('D')))
                else:
                    raise ValueError(
                        "Use 'D', 'M', or 'Y' for window_size with date_col.")

                window_data = data_sorted[(data_sorted[self.date_col] >= start_date) & (
                    data_sorted[self.date_col] < end_date)]
                if not window_data.empty:
                    windows.append(window_data)

                if 'M' in self.step_size:
                    start_date += relativedelta(
                        months=int(self.step_size.strip('M')))
                elif 'Y' in self.step_size:
                    start_date += relativedelta(
                        years=int(self.step_size.strip('Y')))
                elif 'D' in self.step_size:
                    start_date += pd.Timedelta(
                        days=int(self.step_size.strip('D')))
                else:
                    raise ValueError(
                        "Use 'D', 'M', or 'Y' for step_size with date_col.")

        else:
            n_rows = len(data_sorted)

            win_size = int(float(self.window_size.strip('%')) / 100 *
                           n_rows) if '%' in self.window_size else int(self.window_size)
            step = int(float(self.step_size.strip('%')) / 100 *
                       n_rows) if '%' in self.step_size else int(self.step_size)

            windows = []
            for start_idx in range(0, n_rows - win_size + 1, step):
                windows.append(data_sorted.iloc[start_idx:start_idx+win_size])

        return windows

    def train_model(self, X, y):
        if self.custom_model:
            model = clone(self.custom_model)
        else:
            raise ValueError(
                "Please provide a valid scikit-learn compatible custom_model.")

        model.fit(X, y)

        coefs = []
        features = []

        # Intercept
        if hasattr(model, 'intercept_'):
            intercept = model.intercept_
            if isinstance(intercept, np.ndarray):
                coefs.append(intercept[0])
            else:
                coefs.append(intercept)
            features.append('Intercept')

        # Coefficients
        if hasattr(model, 'coef_'):
            coef_array = model.coef_
            if coef_array.ndim > 1:
                coef_array = coef_array[0]  # handle multi-class
            coefs.extend(coef_array.tolist())
            features.extend(X.columns.tolist())

        elif hasattr(model, 'feature_importances_'):
            coefs.extend(model.feature_importances_.tolist())
            features.extend(X.columns.tolist())
        else:
            raise ValueError(
                "The provided model doesn't have accessible coefficients or feature importances.")

        return coefs, features

    def train_models_per_window(self, data, target_col, feature_cols, windows=None):
        # ✅ Use precomputed windows if provided
        if windows is None:
            windows = self.partition_windows(data)

        all_coefficients = []

        for idx, window in enumerate(windows):
            X_window = window[feature_cols].select_dtypes(include=[np.number])
            y_window = window[target_col]

            if X_window.empty:
                raise ValueError(
                    f"No numeric features available in window {idx}.")

            coefs, features = self.train_model(X_window, y_window)

            if len(coefs) != len(features):
                raise ValueError(
                    f"Mismatch in lengths: {len(features)} features vs {len(coefs)} coefficients.")

            if self.date_col and self.date_col in window.columns:
                window_range = (window[self.date_col].min(),
                                window[self.date_col].max())
            else:
                window_range = (f"row_{window.index.min()}",
                                f"row_{window.index.max()}")

            coef_dict = {
                "window_index": idx + 1,   # start counting at 1
                "start": window_range[0],
                "end": window_range[1],
                "coefficients": coefs,
                "features": features
            }
            all_coefficients.append(coef_dict)

        return pd.DataFrame(all_coefficients)

        # --- compute absolute change between consecutive windows ---

        def to_numeric_list(x):
            if isinstance(x, (list, tuple, np.ndarray)):
                return [float(i) for i in x]
            if isinstance(x, (int, float, np.floating, np.integer)):
                return [float(x)]
            try:
                parsed = eval(x) if isinstance(x, str) else x
                if isinstance(parsed, (list, tuple, np.ndarray)):
                    return [float(i) for i in parsed]
                else:
                    return [float(parsed)]
            except Exception:
                return None

        coeffs_list = results_df['coefficients'].apply(
            to_numeric_list).tolist()
        abs_changes = []
        for i, coeffs in enumerate(coeffs_list):
            if i == 0 or coeffs is None or coeffs_list[i-1] is None:
                abs_changes.append(None)
            else:
                prev = coeffs_list[i-1]
                if len(prev) != len(coeffs):
                    abs_changes.append(None)
                else:
                    abs_list = [abs(c - p) for c, p in zip(coeffs, prev)]
                    abs_changes.append(abs_list[0] if len(
                        abs_list) == 1 else abs_list)

        results_df['abs_change'] = abs_changes

        return results_df
