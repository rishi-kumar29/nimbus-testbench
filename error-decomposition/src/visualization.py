import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_curve


def plot_mse_decomposition_plotly(df, output_path):
    w = df['w'].values
    ybar = np.sum(w * df['y_mean'].values)
    fbar = np.sum(w * df['f_mean'].values)

    df = df.copy()
    df['bias2'] = (df['f_mean'] - df['y_mean']) ** 2
    df['pred_var'] = df['var_f']
    df['outcome_var'] = df['var_y']
    df['within_align'] = -2 * df['cov']
    df['between_align'] = -2 * df['w'] * ((df['f_mean'] - fbar) * (df['y_mean'] - ybar))

    df = df.sort_values('mse', ascending=False)

    fig = go.Figure()

    components = [
        ('bias2', 'Bias²', '#4472C4'),
        ('pred_var', 'Prediction variance', '#70AD47'),
        ('outcome_var', 'Outcome variance', '#ED7D31'),
        ('within_align', 'Within alignment', '#A64D79'),
        ('between_align', 'Between alignment', '#FFC000'),
    ]

    for col, name, color in components:
        fig.add_trace(
            go.Bar(
                x=df[col],
                y=df['cluster'].astype(str),
                orientation='h',
                name=name,
                marker_color=color,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=df['mse'],
            y=df['cluster'].astype(str),
            mode='markers',
            name='Cluster MSE',
            marker=dict(color='black', size=9),
        )
    )

    fig.update_layout(
        barmode='relative',
        title='Per-cluster MSE Components (Brier Score Decomposition)',
        template='plotly_white',
        height=600,
    )

    fig.write_html(output_path)


def plot_roc_curve_plotly(y_true, y_pred, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_pred)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random', line=dict(dash='dash')))

    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        template='plotly_white',
        height=500,
    )

    fig.write_html(output_path)
