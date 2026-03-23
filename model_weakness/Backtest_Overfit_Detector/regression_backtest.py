import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import plotly.graph_objects as go
import plotly.io as pio
import warnings
warnings.filterwarnings("ignore")

class RegressionBacktest:
    def __init__(self, model, data: pd.DataFrame, target_col: str, sub_technique: str = None, features: list = None, config: dict = None):
        self.model = model
        self.data = data
        self.target_col = target_col
        self.features = features
        self.sub_technique = sub_technique
        self.config = config or {}
        self.test_size = self.config.get('test_size', 0.3)
        self._results = None

    def table(self):
        """Get results as DataFrame only - no display"""
        if self._results is None:
            self._calculate_results()
        return self._results['metrics_table']

    def plot(self):
        """Display plots only"""
        if self._results is None:
            self._calculate_results()
        self._plot_actual_vs_predicted(self._results['predictions']).show()

    def show(self):
        """Display formatted results only - no DataFrame return"""
        results = self.table()
        
        print("\n" + "="*60)
        print(f"BACKTESTING RESULTS - REGRESSION MODEL")
        print("="*60)
        print(f"Target: {self.target_col} | Features: {len(self.features) if self.features else 'All'} | Technique: {self.sub_technique}")
        print()
        
        print(results.to_string())
        print("="*60)

    def _calculate_results(self):
        """Calculate and store results"""
        train, test = train_test_split(self.data, test_size=self.test_size, shuffle=False)
        
        # Use specified features or all except target
        if self.features is None:
            feature_cols = [col for col in self.data.columns if col != self.target_col]
        else:
            feature_cols = self.features
            
        X_train = train[feature_cols]
        y_train = train[self.target_col]
        X_test = test[feature_cols]
        y_test = test[self.target_col]

        self.model.fit(X_train, y_train)
        pred = self.model.predict(X_test)
        errors = y_test - pred

        metrics_table = pd.DataFrame({
            'Metric': ['ME', 'RMSE', 'MAE', 'MAPE', 'Std Dev', 'RMSE/SD'],
            'Value': [
                np.mean(errors),
                np.sqrt(mean_squared_error(y_test, pred)),
                mean_absolute_error(y_test, pred),
                mean_absolute_percentage_error(y_test, pred) * 100,
                np.std(y_test),
                np.sqrt(mean_squared_error(y_test, pred)) / np.std(y_test)
            ]
        }).set_index('Metric').round(4)

        predictions_df = pd.DataFrame({
            'Actual': y_test, 'Predicted': pred, 'Error': errors
        }, index=y_test.index).round(4)

        self._results = {
            'metrics_table': metrics_table,
            'predictions': predictions_df
        }

    @staticmethod
    def eda_style():
        return dict(
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=60, r=40, t=60, b=60),
                font=dict(family="Arial, sans-serif", size=12, color="black"),
                xaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=False,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=False,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),
                legend=dict(
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray",
                    borderwidth=1
                ),
                shapes=[dict(
                    type="rect",
                    xref="paper", yref="paper",
                    x0=0, y0=0, x1=1, y1=1,
                    line=dict(color="gray", width=2)
                )]
        )

    def _plot_actual_vs_predicted(self, predictions):
        # Simple professional template
        pio.templates.default = "plotly_white"

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=predictions.index, y=predictions['Actual'], mode='lines+markers', 
            name='Actual', line=dict(color='blue', width=1), marker=dict(size=3)
        ))
        fig.add_trace(go.Scatter(
            x=predictions.index, y=predictions['Predicted'], mode='lines+markers', 
            name='Predicted', line=dict(color='red', width=1), marker=dict(size=3)
        ))
        fig.update_layout(
            title='Actual vs Predicted - Regression',
            xaxis_title='Index',
            yaxis_title='Value',
            height=400,
            width=800
        )
        fig.update_layout(**self.eda_style())
        return fig