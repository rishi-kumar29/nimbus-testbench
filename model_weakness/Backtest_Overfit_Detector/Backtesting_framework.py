# ------------------ backtesting_framework.py ------------------
from sdk.nimbus_testbench.model_weakness.Backtest_Overfit_Detector.classification_backtest import ClassificationBacktest
from sdk.nimbus_testbench.model_weakness.Backtest_Overfit_Detector.regression_backtest import RegressionBacktest
from sdk.nimbus_testbench.model_weakness.Backtest_Overfit_Detector.time_series_backtest import TimeSeriesBacktest


class BacktestingFramework:
    def __init__(self, model, data, model_type: str, sub_technique: str = None, target_col: str = None, features: list = None, config=None, time_col: str = None):
        self.model = model
        self.data = data
        self.model_type = model_type.lower()
        self.sub_technique = sub_technique
        self.target_col = target_col
        self.features = features
        self.config = config or {}
        self.time_col = time_col

        if self.model_type == 'classification':
            if self.sub_technique is None:
                self.sub_technique = 'rank_order'
            self.backtester = ClassificationBacktest(
                model, data, target_col, self.sub_technique, self.features, self.config)
        elif self.model_type == 'regression':
            self.backtester = RegressionBacktest(
                model, data, target_col, self.sub_technique, self.features, self.config)
        elif self.model_type == 'time_series':
            self.backtester = TimeSeriesBacktest(
                model, data, target_col, self.sub_technique, self.features, self.config, time_col=self.time_col)
        else:
            raise ValueError(f"Unsupported model_type {model_type}")

    def table(self):
        return self.backtester.table()

    def plot(self):
        self.backtester.plot()

    def show(self):
        self.backtester.show()
