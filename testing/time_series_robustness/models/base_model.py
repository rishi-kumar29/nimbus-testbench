from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator

class TimeSeriesModelWrapper(BaseEstimator, ABC):
    def __init__(self):
        self._model = None
        self._fitted = False
        self._last_error = None
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'TimeSeriesModelWrapper':
        pass
        
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pass
        
    @property
    @abstractmethod
    def model_params(self) -> dict:
        pass

    def _ensure_frequency(self, y: pd.Series) -> pd.Series:
        if y.index.freq is None:
            try:
                return y.asfreq('D')
            except ValueError:
                return y.asfreq('MS')
        return y