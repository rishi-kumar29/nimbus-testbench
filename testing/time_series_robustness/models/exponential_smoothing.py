import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from .base_model import TimeSeriesModelWrapper

class ExponentialSmoothingWrapper(TimeSeriesModelWrapper):

    def __init__(self, trend='add', seasonal=None, seasonal_periods=None):
        super().__init__()
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'ExponentialSmoothingWrapper':
        # ExponentialSmoothing doesn't support exogenous variables, so we ignore X
        y = self._ensure_frequency(y)
        
        seasonal = self.seasonal
        seasonal_periods = self.seasonal_periods
        if (seasonal is not None and seasonal_periods is not None and 
            len(y) < 2 * seasonal_periods):
            seasonal = None
            seasonal_periods = None
            
        try:
            self._model = ExponentialSmoothing(
                y,
                trend=self.trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                initialization_method='estimated'
            ).fit()
            self._fitted = True
        except Exception as e:
            self._last_error = str(e)
            self._fitted = False
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            return np.full(len(X), np.nan)
        try:
            # ExponentialSmoothing doesn't use X for prediction, only for index
            start = X.index[0]
            end = X.index[-1]
            preds = self._model.predict(start=start, end=end)
            
            # Ensure predictions align with X index
            if isinstance(preds, pd.Series):
                return preds.reindex(X.index, method='ffill').values
            else:
                # Create index for predictions
                pred_index = pd.date_range(start=start, end=end, periods=len(preds))
                pred_series = pd.Series(preds, index=pred_index[:len(preds)])
                return pred_series.reindex(X.index, method='ffill').values
        except Exception as e:
            self._last_error = str(e)
            return np.full(len(X), np.nan)
    
    @property
    def model_params(self) -> dict:
        return {
            'trend': self.trend,
            'seasonal': self.seasonal,
            'seasonal_periods': self.seasonal_periods
        }