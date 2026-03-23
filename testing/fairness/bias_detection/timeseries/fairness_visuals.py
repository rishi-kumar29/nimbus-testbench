import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

def plot_forecast_comparison(results, group_name, ylabel='Event Metric'):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=results['train_data'].index, y=results['train_data'], name='Training Data', mode='lines', line=dict(color='gray')))
    fig.add_trace(go.Scatter(x=results['test_data'].index, y=results['test_data'], name='Actual Data', mode='lines', line=dict(color='royalblue', width=2)))
    fig.add_trace(go.Scatter(x=results['forecast'].index, y=results['forecast'], name='Predicted Forecast', mode='lines', line=dict(color='black', dash='dash')))
    fig.update_layout(title=f'<b>Forecast vs. Actuals for {group_name}</b>', template='plotly_white', xaxis_title='Date', yaxis_title=ylabel)
    fig.show()


def plot_mitigation_impact(original_metrics_1, original_metrics_2, corrected_metrics_1, corrected_metrics_2, group_names):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("<b>MAE Comparison</b><br>(Lower is Better)", "<b>Bias Comparison</b><br>(Closer to Zero is Better)"))
    
    original_color = '#99BFF5'
    corrected_color = '#141544'

    fig.add_trace(go.Bar(x=group_names, y=[original_metrics_1['mae'], original_metrics_2['mae']], name='Original MAE', marker_color=original_color), row=1, col=1)
    fig.add_trace(go.Bar(x=group_names, y=[corrected_metrics_1['mae'], corrected_metrics_2['mae']], name='Corrected MAE', marker_color=corrected_color), row=1, col=1)
    
    fig.add_trace(go.Bar(x=group_names, y=[original_metrics_1['bias_me'], original_metrics_2['bias_me']], name='Original Bias', marker_color=original_color), row=1, col=2)
    fig.add_trace(go.Bar(x=group_names, y=[corrected_metrics_1['bias_me'], corrected_metrics_2['bias_me']], name='Corrected Bias', marker_color=corrected_color), row=1, col=2)
    
    fig.update_layout(title_text='<b>Impact of Post-Processing Mitigation on Time Series</b>', barmode='group', template='plotly_white')
    fig.show()


def plot_mitigated_forecasts(results, corrected_forecast, group_name, ylabel='Event Metric'):
    fig = go.Figure()

    original_color = '#99BFF5'
    corrected_color = '#141544'
    
    fig.add_trace(go.Scatter(x=results['test_data'].index, y=results['test_data'], name='Actual Data', mode='lines', line=dict(color='royalblue')))
    fig.add_trace(go.Scatter(x=results['forecast'].index, y=results['forecast'], name='Original Forecast (Biased)', mode='lines', line=dict(color=original_color, dash='dash')))
    fig.add_trace(go.Scatter(x=corrected_forecast.index, y=corrected_forecast, name='Corrected Forecast (Fairer)', mode='lines', line=dict(color=corrected_color, width=2.5)))
    
    fig.update_layout(title=f'<b>Mitigation Comparison for {group_name}</b>', template='plotly_white', xaxis_title='Date', yaxis_title=ylabel)
    fig.show()


def plot_fairness_bar_chart(metric_series, title, y_axis_title, color_scale='RdBu_r', add_zeroline=True):
    fig = px.bar(metric_series, x=metric_series.index, y=metric_series.values, title=f'<b>{title}</b>', labels={'x': 'Subgroup', 'y': y_axis_title}, template='plotly_white', color=metric_series.values, color_continuous_scale=color_scale)
    if add_zeroline:
        fig.add_hline(y=0, line_dash="dash", line_color="black")
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    fig.show()


def plot_rolling_bias(results_1, results_2, group_names, date_col='date'):
    def prep_df(res, name):
        err = res['forecast'] - res['test_data']
        roll = err.rolling(window=30).mean()
        df = roll.rename('error').to_frame().assign(Group=name)
        df[date_col] = res['test_data'].index
        return df

    df_error_plot = pd.concat([
        prep_df(results_1, group_names[0]),
        prep_df(results_2, group_names[1])
    ])

    fig = px.line(
        df_error_plot,
        x=date_col,
        y='error',
        color='Group',
        title='30-Day Rolling Average of Forecast Error (Bias)',
        labels={date_col: 'Date', 'error': 'Average Error (Forecast - Actual)'},
        template='plotly_white'
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black", annotation_text="Ideal (No Bias)")
    fig.show()


def plot_daily_worst_case_loss(results_1, results_2, date_col='date'):
    loss_1 = (results_1['forecast'] - results_1['test_data'])**2
    loss_2 = (results_2['forecast'] - results_2['test_data'])**2
    
    df = pd.DataFrame({
        'loss_1': loss_1,
        'loss_2': loss_2
    }, index=results_1['test_data'].index)
    
    df['worst_loss'] = df.max(axis=1)
    df = df.reset_index().rename(columns={results_1['test_data'].index.name or 'index': date_col})

    fig = px.area(
        df,
        x=date_col,
        y='worst_loss',
        title='Instantaneous Fairness: Daily Worst-Case Loss Over Time',
        labels={'worst_loss': 'Squared Error (Loss)', date_col: 'Date'},
        template='plotly_white'
    )
    fig.update_layout(showlegend=False)
    fig.show()


def plot_rolling_bias_comparison(results_1, corrected_forecast_1, results_2, corrected_forecast_2, group_names, date_col='date'):
    def make_rows(res, corr, name):
        orig_err = res['forecast'] - res['test_data']
        corr_err = corr - res['test_data']
        
        d1 = orig_err.rolling(30).mean().to_frame('Error').assign(Group=name, Type='Original')
        d1[date_col] = res['test_data'].index
        
        d2 = corr_err.rolling(30).mean().to_frame('Error').assign(Group=name, Type='Corrected')
        d2[date_col] = res['test_data'].index
        return pd.concat([d1, d2])

    df_plot = pd.concat([
        make_rows(results_1, corrected_forecast_1, group_names[0]),
        make_rows(results_2, corrected_forecast_2, group_names[1])
    ])

    fig = px.line(
        df_plot,
        x=date_col,
        y='Error',
        color='Group',
        line_dash='Type',
        title='<b>30-Day Rolling Bias: Before vs. After Mitigation</b>',
        labels={'Error': 'Average Error (Bias)', date_col: 'Date'},
        template='plotly_white'
    )
    fig.add_hline(y=0, line_dash="dot", line_color="black")
    fig.show()


def plot_initial_timeseries(ts_1, ts_2, group_names, ylabel='Event Count', date_col='date'):
    df_plot = pd.concat([
        ts_1.to_frame('count').assign(Group=group_names[0]),
        ts_2.to_frame('count').assign(Group=group_names[1])
    ]).reset_index().rename(columns={ts_1.index.name or 'index': date_col})

    fig = px.line(
        df_plot,
        x=date_col,
        y='count',
        color='Group',
        title='Daily Events Over Time',
        labels={date_col: 'Date', 'count': ylabel},
        template='plotly_white'
    )
    
    fig.show()


def plot_cumulative_bias_impact(results, corrected_forecast, group_name, date_col='date'):
    error_orig = results['forecast'] - results['test_data']
    error_corr = corrected_forecast - results['test_data']
    
    cumsum_orig = error_orig.cumsum()
    cumsum_corr = error_corr.cumsum()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=results[date_col], y=cumsum_orig, 
        mode='lines', name='Original Accumulated Error',
        line=dict(color='#EF553B', width=2),
        fill='tozeroy'
    ))
    
    fig.add_trace(go.Scatter(
        x=results[date_col], y=cumsum_corr, 
        mode='lines', name='Mitigated Accumulated Error',
        line=dict(color='#00CC96', width=3)
    ))
    
    fig.add_hline(y=0, line_dash="dot", annotation_text="Zero Net Deficit", line_color="black")
    
    fig.update_layout(
        title=f"<b>Cumulative Risk Impact: {group_name}</b><br>Total Under/Over-Estimation of Defaults over Time",
        xaxis_title="Date",
        yaxis_title="Cumulative Error (Sum of Differences)",
        template='plotly_white'
    )
    fig.show()


def plot_error_distribution(results, corrected_forecast, group_name):
    error_orig = results['forecast'] - results['test_data']
    error_corr = corrected_forecast - results['test_data']
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=error_orig, name='Original Error Dist.',
        opacity=0.6, marker_color='#EF553B', nbinsx=30
    ))
    
    fig.add_trace(go.Histogram(
        x=error_corr, name='Mitigated Error Dist.',
        opacity=0.6, marker_color='#00CC96', nbinsx=30
    ))
    
    fig.add_vline(x=0, line_dash="solid", line_color="black", annotation_text="Perfect Calibration")
    
    fig.update_layout(
        title=f"<b>Model Calibration Check: {group_name}</b><br>Are errors centered at zero?",
        xaxis_title="Prediction Error (Forecast - Actual)",
        yaxis_title="Frequency (Days)",
        barmode='overlay',
        template='plotly_white'
    )
    fig.show()