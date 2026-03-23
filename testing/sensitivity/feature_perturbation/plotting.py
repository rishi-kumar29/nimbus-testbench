import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def plot_sensitivity(summary_df, details_df, interactive=False):
    """
    Plots:
      1. Interactive barplot using Plotly
      2. CDF (Empirical Cumulative Distribution Function) of sensitivity deltas using Plotly

    Parameters:
      summary_df : DataFrame with at least ['Feature', 'Sensitivity_Score', 'Volatility', 'Over_Reliance', 'Sensitivity_Flag']
      details_df : DataFrame with ['Feature', 'Delta']
      interactive : (unused) included for compatibility
    """
    # --- INTERACTIVE BARPLOT ---
    fig_bar = px.bar(
        summary_df,
        x='Feature',
        y='Sensitivity_Score',
        color='Volatility',
        title='Feature Sensitivity',
        hover_data=['Over_Reliance', 'Sensitivity_Flag']
    )
    fig_bar.update_layout(xaxis_title='Feature',
                          yaxis_title='Sensitivity Score')

    # --- CDF PLOT USING PLOTLY ---
    fig_cdf = go.Figure()

    for feature in details_df['Feature'].unique():
        deltas = details_df.loc[details_df['Feature'] ==
                                feature, 'Delta'].abs().sort_values().values
        cdf = np.arange(1, len(deltas) + 1) / len(deltas)
        fig_cdf.add_trace(go.Scatter(
            x=deltas,
            y=cdf,
            mode='lines',
            name=feature
        ))

    fig_cdf.update_layout(
        title='CDF of Sensitivity Deltas by Feature',
        xaxis_title='Absolute Prediction Delta',
        yaxis_title='Cumulative Proportion',
        legend_title='Feature'
    )
    return {
        "sensitivity_bar": fig_bar,
        "sensitivity_cdf": fig_cdf
    }
