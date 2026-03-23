import pandas as pd
import numpy as np
from statsmodels.api import OLS, add_constant
from .base_model import TimeSeriesModelWrapper

class OLSTimeSeriesWrapper(TimeSeriesModelWrapper):
    
    def __init__(self, 
                 fit_intercept=True,
                 autocorrelation_lags=0):
        super().__init__()
        self.fit_intercept = fit_intercept
        self.autocorrelation_lags = autocorrelation_lags
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'OLSTimeSeriesWrapper':
        try:
            if self.fit_intercept:
                X_ = add_constant(X)
            else:
                X_ = X.copy()
            
            if self.autocorrelation_lags > 0:
                for lag in range(1, self.autocorrelation_lags + 1):
                    X_[f'lag_{lag}'] = y.shift(lag)
                valid_idx = ~X_.isna().any(axis=1)
                X_ = X_[valid_idx]
                y_ = y[valid_idx]
            else:
                y_ = y.copy()
            
            self._model = OLS(y_, X_).fit()
            self._fitted = True
        except Exception as e:
            self._last_error = str(e)
            self._fitted = False
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        
        if not self._fitted:
            return np.full(len(X), np.nan)
            
        try:
            if self.fit_intercept:
                X_ = add_constant(X)
            else:
                X_ = X.copy()
                
            if self.autocorrelation_lags > 0:
                # For proper time series prediction, we'd need to implement
                # recursive prediction using previous predictions as lags
                # This simplified version just returns NaN
                return np.full(len(X), np.nan)
                
            return self._model.predict(X_)
        except Exception as e:
            self._last_error = str(e)
            return np.full(len(X), np.nan)
    
    @property
    def model_params(self) -> dict:
        return {
            'fit_intercept': self.fit_intercept,
            'autocorrelation_lags': self.autocorrelation_lags
        }