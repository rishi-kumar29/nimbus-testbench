from typing import Any
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def bar_importance(df: pd.DataFrame, title: str = "Feature Importance") -> go.Figure:
    fig = go.Figure(go.Bar(x=df["Importance"], y=df["Feature"], orientation="h"))
    fig.update_layout(title=title, xaxis_title="Importance", yaxis_title="Feature", height=520)
    return fig


def density_comparison(x1, x2, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=x2, histnorm="probability", name="Remaining"))
    fig.add_trace(go.Histogram(x=x1, histnorm="probability", name="UnReliable"))
    fig.update_layout(title=title)
    return fig
