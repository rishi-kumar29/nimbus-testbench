import pandas as pd
import numpy as np
try:
    from prophet import Prophet  # fbprophet (old) is now prophet
    _PROPHET_AVAILABLE = True
except ImportError:
    Prophet = None
    _PROPHET_AVAILABLE = False
from .base_model import TimeSeriesModelWrapper


class ProphetWrapper(TimeSeriesModelWrapper):

    def __init__(self,
                 seasonality_mode='additive',
                 yearly_seasonality=True,
                 weekly_seasonality=False,
                 daily_seasonality=False,
                 changepoint_prior_scale=0.05):
        super().__init__()
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'ProphetWrapper':
        if not _PROPHET_AVAILABLE:
            # Mark as unfitted and record reason; downstream predict() will return NaNs
            self._last_error = "prophet package is not installed"
            self._fitted = False
            return self
        df = pd.DataFrame({
            'ds': y.index,
            'y': y.values
        })

        self.regressor_cols = X.columns.tolist()

        try:
            self._model = Prophet(
                seasonality_mode=self.seasonality_mode,
                yearly_seasonality=self.yearly_seasonality,
                weekly_seasonality=self.weekly_seasonality,
                daily_seasonality=self.daily_seasonality,
                changepoint_prior_scale=self.changepoint_prior_scale
            )

            for col in self.regressor_cols:
                self._model.add_regressor(col)

            df = df.merge(X, left_on='ds', right_index=True)

            self._model.fit(df)
            self._fitted = True
        except Exception as e:
            self._last_error = str(e)
            self._fitted = False
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            return np.full(len(X), np.nan)

        try:
            future = pd.DataFrame({'ds': X.index})

            for col in self.regressor_cols:
                future[col] = X[col].values

            forecast = self._model.predict(future)
            return forecast['yhat'].values
        except Exception as e:
            self._last_error = str(e)
            return np.full(len(X), np.nan)

    @property
    def model_params(self) -> dict:
        return {
            'seasonality_mode': self.seasonality_mode,
            'yearly_seasonality': self.yearly_seasonality,
            'weekly_seasonality': self.weekly_seasonality,
            'daily_seasonality': self.daily_seasonality,
            'changepoint_prior_scale': self.changepoint_prior_scale
        }
