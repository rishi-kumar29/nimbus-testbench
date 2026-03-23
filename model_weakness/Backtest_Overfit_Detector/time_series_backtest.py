# ------------------ time_series_backtest.py ------------------
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import plotly.graph_objects as go
import plotly.io as pio
import warnings
warnings.filterwarnings("ignore")


class TimeSeriesBacktest:
    def __init__(
        self,
        model,
        data,                 # pd.DataFrame or CSV path
        target_col: str,
        sub_technique: str = None,
        features: list = None,
        config: dict = None,
        time_col: str = None  # Column to use as datetime index
    ):
        self.model = model
        self.target_col = target_col
        self.sub_technique = sub_technique
        self.features = features
        self.config = config or {}

        # -------- Load CSV or copy DataFrame --------
        if isinstance(data, str):
            self.data = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            self.data = data.copy()
        else:
            raise ValueError("`data` must be a pd.DataFrame or CSV path")

        # -------- Handle time column --------
        if time_col is not None:
            self.data[time_col] = pd.to_datetime(
                self.data[time_col], errors='coerce')
            self.data.set_index(time_col, inplace=True)
            self.data.sort_index(inplace=True)

        self._results = None

    # ---------------- Table, Plot, Show ----------------
    def table(self):
        if self._results is None:
            self._calculate_results()
        return self._results['metrics_table']

    def plot(self):
        if self._results is None:
            self._calculate_results()
        self._plot_actual_vs_predicted(self._results['predictions']).show()

    def show(self):
        results = self.table()
        print("\n" + "="*60)
        print(f"BACKTESTING RESULTS - TIME SERIES MODEL")
        print("="*60)
        print(
            f"Target: {self.target_col} | Features: {len(self.features) if self.features else 'All'} | Technique: {self.sub_technique}")
        print()
        print(results.to_string())
        print("="*60)

    # ---------------- Internal Calculation ----------------
    def _calculate_results(self):
        split_type = self.config.get('split_type', 'percent')

        if split_type == 'percent':
            test_size = self.config.get('test_size', 0.3)
            train = self.data.iloc[:int(len(self.data) * (1 - test_size))]
            test = self.data.iloc[int(len(self.data) * (1 - test_size)):]
        elif split_type == 'span':
            test_span = self.config.get('test_span')
            if test_span is None or len(test_span) != 2:
                raise ValueError(
                    "For 'span' split_type, 'test_span' must be provided as (start, end)")
            start, end = test_span
            test = self.data.loc[start:end]
            train = self.data.loc[:start].iloc[:-1]
        else:
            raise ValueError("split_type must be either 'percent' or 'span'")

        # ---------------- Prepare data ----------------
        y_train = train[self.target_col]
        y_test = test[self.target_col]
        X_train = train[self.features] if self.features else None
        X_test = test[self.features] if self.features else None

        # ---------------- Fit model ----------------
        if hasattr(self.model, 'fit'):
            # Rebuild the model with actual training data
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            from statsmodels.tsa.arima.model import ARIMA

            if isinstance(self.model, SARIMAX):
                fitted_model = SARIMAX(
                    endog=y_train,
                    exog=X_train,
                    order=self.model.order,
                    seasonal_order=self.model.seasonal_order
                ).fit(disp=False)
            elif isinstance(self.model, ARIMA):
                fitted_model = ARIMA(
                    endog=y_train,
                    exog=X_train,
                    order=self.model.order
                ).fit()
            else:
                raise TypeError(
                    "Unsupported model type for TimeSeriesBacktest")
        else:
            raise AttributeError(
                "Provided model does not have a 'fit()' method.")

        # ---------------- Predictions ----------------
        pred_result = fitted_model.get_prediction(
            start=y_test.index[0], end=y_test.index[-1], exog=X_test, dynamic=True)
        pred = pred_result.predicted_mean.reindex(y_test.index).round(4)
        actual = y_test
        errors = actual - pred

        valid = actual.notna() & pred.notna()
        actual_valid = actual[valid]
        pred_valid = pred[valid]
        errors_valid = actual_valid - pred_valid

        metrics_table = pd.DataFrame({
            'Metric': ['ME', 'RMSE', 'MAE', 'MAPE', 'Std Dev', 'RMSE/SD'],
            'Value': [
                np.mean(errors_valid),
                np.sqrt(mean_squared_error(actual_valid, pred_valid)),
                mean_absolute_error(actual_valid, pred_valid),
                mean_absolute_percentage_error(actual_valid, pred_valid),
                np.std(actual_valid),
                np.sqrt(mean_squared_error(actual_valid, pred_valid)) /
                np.std(actual_valid)
            ]
        }).set_index('Metric').round(4)

        predictions_df = pd.DataFrame(
            {'Actual': actual, 'Predicted': pred, 'Error': errors})

        self._results = {'metrics_table': metrics_table,
                         'predictions': predictions_df}

    # ---------------- Plotting ----------------
    @staticmethod
    def eda_style():
        return dict(
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=60, r=40, t=60, b=60),
            font=dict(family="Arial, sans-serif", size=12, color="black"),
            xaxis=dict(showgrid=True, gridcolor="lightgray", zeroline=False,
                       showline=True, linecolor="gray", mirror=True),
            yaxis=dict(showgrid=True, gridcolor="lightgray", zeroline=False,
                       showline=True, linecolor="gray", mirror=True),
            legend=dict(bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray", borderwidth=1),
            shapes=[dict(type="rect", xref="paper", yref="paper", x0=0,
                         y0=0, x1=1, y1=1, line=dict(color="gray", width=2))]
        )

    def _plot_actual_vs_predicted(self, predictions):
        predictions = predictions.copy()
        pio.templates.default = "plotly_white"

        if not isinstance(predictions.index, pd.DatetimeIndex):
            predictions.index = pd.to_datetime(
                predictions.index, errors='coerce')

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=predictions.index, y=predictions['Actual'], mode='lines',
                                 name='Actual', line=dict(color='blue', width=1)))
        fig.add_trace(go.Scatter(x=predictions.index, y=predictions['Predicted'], mode='lines',
                                 name='Predicted', line=dict(color='red', width=1)))
        fig.update_layout(title='Actual vs Predicted - Time Series',
                          xaxis_title='Date', yaxis_title='Value',
                          height=400, width=800, xaxis=dict(type='date', tickformat='%Y-%m-%d'))
        fig.update_layout(**self.eda_style())
        return fig
