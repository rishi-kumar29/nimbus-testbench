import numpy as np
import pandas as pd
from plotly.subplots import make_subplots
import plotly.graph_objects as go


class DiagnoseResult:
    """Stores and visualizes diagnostic results."""

    def __init__(self, table, feature_results, metric, threshold):
        self.table = table
        self.feature_results = feature_results
        self.metric = metric.upper()
        self.threshold = threshold

    def plot(self):
        """Generate diagnostic plots per feature."""
        if not self.feature_results:
            raise ValueError("Plot only available for slicing results.")

        def convert_intervals(data):
            """Convert pandas Interval data to strings for plotting."""
            if isinstance(data, pd.DataFrame):
                data = data.copy()
                for col in data.columns:
                    if data[col].dtype.name == "interval" or pd.api.types.is_interval_dtype(data[col]):
                        data[col] = data[col].astype(str)
                    else:
                        data[col] = data[col].apply(lambda x: str(x) if isinstance(x, pd.Interval) else x)
                return data
            elif isinstance(data, list):
                return [str(x) if isinstance(x, pd.Interval) else x for x in data]
            elif isinstance(data, dict):
                return {str(k) if isinstance(k, pd.Interval) else k: v for k, v in data.items()}
            return data
        figs=[]
        for feat, res in self.feature_results.items():
            df = convert_intervals(res['bin_scores'])
            counts = convert_intervals(res['bin_counts'])
            bins = convert_intervals(res['all_bins'])

            if not bins:
                continue

            x = list(range(len(bins)))
            score_map = {str(b): s for b, s in zip(df['bin'], df['score'])}

            y = []
            for b in bins:
                val = score_map.get(str(b), 0)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    val = 0
                y.append(val)

            if isinstance(counts, dict):
                count_vals = [counts.get(str(b), 0) or 0 for b in bins]
            else:
                count_vals = [0] * len(bins)

            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=False,
                vertical_spacing=0.04,
                row_heights=[0.65, 0.35],
                subplot_titles=("Slicing Accuracy Test", None)
            )

            # --- Automatic Y-axis range calculation ---
            if len(y) > 0:
                y_min = min(y)
                y_max = max(y)
            else:
                y_min, y_max = 0, 1

            if self.threshold is not None:
                y_min = min(y_min, self.threshold)
                y_max = max(y_max, self.threshold)

            if y_min == y_max:
                y_min -= 0.1 * abs(y_min) if y_min != 0 else -0.1
                y_max += 0.1 * abs(y_max) if y_max != 0 else 0.1

            padding = 0.05 * (y_max - y_min)
            y_min -= padding
            y_max += padding

            # --- Top: metric line chart (horizontal grid lines only) ---
            fig.add_trace(
                go.Scatter(
                    x=x, y=y,
                    mode='lines',
                    name=self.metric,
                    line=dict(color='#267db7', width=2.5)
                ),
                row=1, col=1
            )

            # Apply calculated range
            fig.update_yaxes(range=[y_min, y_max], row=1, col=1)

            if self.threshold is not None:
                fig.add_hline(
                    y=self.threshold,
                    line=dict(color="#D82C20", width=2, dash="dot"),
                    row=1, col=1
                )

            # --- Bottom: bar chart ---
            fig.add_trace(
                go.Bar(
                    x=x, y=count_vals,
                    name="Count",
                    marker=dict(color='#267db7'),
                    opacity=0.85
                ),
                row=2, col=1
            )

            # Align x ranges for both
            fig.update_xaxes(range=[-0.5, len(bins) - 0.5], row=1, col=1)
            fig.update_xaxes(range=[-0.5, len(bins) - 0.5], row=2, col=1)

            # --- Grid and borders setup ---

            # Top: horizontal grid lines + border
            fig.update_yaxes(
                showgrid=True,
                gridcolor="#999696",
                gridwidth=1,
                zeroline=False,
                showline=True,
                linewidth=2,
                linecolor="black",
                mirror=True,
                row=1, col=1
            )
            fig.update_xaxes(
                showgrid=False,
                showline=True,
                linewidth=2,
                linecolor="black",
                mirror=True,
                row=1, col=1
            )

            # Bottom: vertical grid lines + border
            fig.update_xaxes(
                title_text=feat,
                tickvals=x,
                ticktext=[str(b) for b in bins],
                showgrid=True,  # enable vertical gridlines
                gridcolor="#999696",
                gridwidth=1,
                showline=True,
                linewidth=2,
                linecolor="black",
                mirror=True,
                row=2, col=1
            )
            fig.update_yaxes(
                title_text="Count",
                showgrid=False,
                zeroline=False,
                showline=True,
                linewidth=2,
                linecolor="black",
                mirror=True,
                row=2, col=1
            )

            # --- Layout ---
            fig.update_layout(
                height=750,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="white",
                showlegend=True,
                margin=dict(l=60, r=30, t=70, b=60),
                font=dict(size=13, family="Arial", color="black"),
            )

            fig.show()
            figs.append(fig)
        return figs