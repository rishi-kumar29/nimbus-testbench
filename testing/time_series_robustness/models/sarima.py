import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from .base_model import TimeSeriesModelWrapper

class SARIMAWrapper(TimeSeriesModelWrapper):
    def __init__(self, order=(1,0,0), seasonal_order=(0,0,0,12), enforce_stationarity=False):
        super().__init__()
        self.order = order
        self.seasonal_order = seasonal_order
        self.enforce_stationarity = enforce_stationarity
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'SARIMAWrapper':
        # Align X and y indices first
        common_idx = X.index.intersection(y.index)
        if len(common_idx) == 0:
            self._last_error = "X and y indices do not overlap"
            self._fitted = False
            return self
            
        X_aligned = X.loc[common_idx]
        y_aligned = y.loc[common_idx]
        
        # Ensure frequency after alignment
        y_aligned = self._ensure_frequency(y_aligned)
        # Re-align X with y after frequency adjustment
        X_aligned = X_aligned.reindex(y_aligned.index, method='ffill')
        
        # Drop rows where either y or X has NaN
        valid_idx = ~(y_aligned.isna() | X_aligned.isna().any(axis=1))
        y_clean = y_aligned[valid_idx]
        X_clean = X_aligned[valid_idx]
        
        if len(y_clean) == 0:
            self._last_error = "No valid data after alignment"
            self._fitted = False
            return self
        
        seasonal_period = self.seasonal_order[3]
        if len(y_clean) < 2 * seasonal_period:
            adj_order = list(self.seasonal_order)
            adj_order[0] = adj_order[2] = 0
            seasonal_order = tuple(adj_order)
        else:
            seasonal_order = self.seasonal_order
            
        try:
            self._model = SARIMAX(
                y_clean,
                exog=X_clean,
                order=self.order,
                seasonal_order=seasonal_order,
                enforce_stationarity=self.enforce_stationarity
            ).fit(disp=False)
            # Store the index used for fitting to help with prediction alignment
            self._fitted_index = y_clean.index
            self._fitted = True
        except Exception as e:
            self._last_error = str(e)
            self._fitted = False
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            return np.full(len(X), np.nan)
        try:
            start = X.index[0]
            end = X.index[-1]
            
            # Align X with the model's expected frequency/structure
            # Create a date range matching the prediction period
            if hasattr(self._fitted_index, 'freq') and self._fitted_index.freq is not None:
                pred_index = pd.date_range(start=start, end=end, freq=self._fitted_index.freq)
            else:
                # If no frequency, try to infer or use X's index
                pred_index = pd.date_range(start=start, end=end, periods=len(X))
            
            # Reindex X to match prediction index
            X_pred = X.reindex(pred_index, method='ffill')
            
            # Use aligned X for exog
            preds = self._model.predict(start=start, end=end, exog=X_pred)
            
            # Ensure predictions align with X index
            if isinstance(preds, pd.Series):
                return preds.reindex(X.index, method='ffill').values
            else:
                # Create series with pred_index
                pred_series = pd.Series(preds, index=pred_index[:len(preds)])
                return pred_series.reindex(X.index, method='ffill').values
        except Exception as e:
            self._last_error = str(e)
            return np.full(len(X), np.nan)
    
    @property
    def model_params(self) -> dict:
        return {
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'enforce_stationarity': self.enforce_stationarity
        }