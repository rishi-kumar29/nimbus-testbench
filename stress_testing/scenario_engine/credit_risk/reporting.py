import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from core import load_data
from .scenario_engine import CreditStressTester
from .mapping_config import CreditPortfolioConfig, CreditModelConfig

def run_batch_stress_test(
    portfolio_path: str, 
    mapping_path: str, 
    scenario_dict: dict,
    portfolio_config: CreditPortfolioConfig,
    model_config: CreditModelConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    summary_data = []
    all_results_list = []

    print(f"Starting batch run for {len(scenario_dict)} scenarios")

    print(f"Loading portfolio: {portfolio_path}")
    portfolio_df = load_data(portfolio_path)
    print(f"Loading mapping: {mapping_path}")
    mapping_df = load_data(mapping_path)
    
    tester = CreditStressTester(portfolio_config, model_config)

    for scenario_name, file_path in scenario_dict.items():
        if not os.path.exists(file_path):
            print(f"Warning: File not found {file_path}. Skipping '{scenario_name}'.")
            continue
        
        print(f"Running: {scenario_name}...")
        
        try:
            scenario_df = load_data(file_path)
            
            results_df = tester.run_stress_test(portfolio_df, scenario_df, mapping_df)
            
            total_cumulative_loss = results_df['Stressed_EL'].sum()
            peak_stressed_loss = results_df['Stressed_EL'].max()
            baseline_loss = results_df['Baseline_EL'].mean() 
            
            summary_data.append({
                "Scenario": scenario_name,
                "Total Cumulative Loss": total_cumulative_loss,
                "Peak Stressed Loss": peak_stressed_loss,
                "Baseline Loss": baseline_loss
            })
            
            results_df['Scenario'] = scenario_name
            all_results_list.append(results_df)

        except Exception as e:
            print(f"Error running scenario '{scenario_name}': {e}")
            
    summary_df = pd.DataFrame(summary_data)
    if all_results_list:
        combined_df = pd.concat(all_results_list).reset_index()
    else:
        combined_df = pd.DataFrame()
    
    print("Batch run complete")
    
    return summary_df, combined_df


def plot_summary_bar(summary_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        summary_df, 
        x='Scenario', 
        y='Total Cumulative Loss', 
        color='Scenario',
        title='Total Cumulative Credit Loss Across All Scenarios'
    )
    fig.update_layout(
        xaxis_title="Scenario",
        yaxis_title="Total Credit Loss ($)",
        yaxis_tickformat=",.0f"
    )
    return fig


def plot_summary_table(summary_df: pd.DataFrame, 
                         columns: list = None) -> go.Figure:
    if columns is None:
        columns = summary_df.columns
        
    table_df = summary_df[columns]
    
    formats = []
    for col in table_df.columns:
        if pd.api.types.is_numeric_dtype(table_df[col]):
            formats.append(",.2f")
        else:
            formats.append(None)
    
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=[f'<b>{col}</b>' for col in table_df.columns],
            line_color='darkslategray',
            fill_color='royalblue',
            align='left',
            font=dict(color='white', size=14)
        ),
        cells=dict(
            values=[table_df[col] for col in table_df.columns],
            line_color='darkslategray',
            fill_color='lightcyan',
            align='left',
            font=dict(color='darkslategray', size=12),
            format=formats
        )
    )])
    
    fig.update_layout(title='Credit Loss Summary Table')
    return fig


def plot_combined_timeseries(combined_df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        combined_df, 
        x='Date', 
        y='Stressed_EL', 
        color='Scenario',
        title='Stressed Expected Loss (EL) Over Time by Scenario'
    )
    
    baseline_el = combined_df['Baseline_EL'].mean()
    if pd.notna(baseline_el):
        fig.add_hline(
            y=baseline_el, 
            line_dash="dash", 
            annotation_text="Baseline EL", 
            annotation_position="bottom right"
        )
        
    fig.update_layout(
    yaxis_title="Stressed Expected Loss ($)",
    yaxis_tickformat=",.0f",
    legend_title_text='Scenario',
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=-0.7,
        xanchor="center",
        x=0.5
    )
)
    return fig


def plot_loss_deviation_table(summary_df: pd.DataFrame) -> go.Figure:
    impact_df = summary_df[['Scenario', 'Baseline Loss', 'Peak Stressed Loss']].copy()
    impact_df['Impact (Peak vs Baseline)'] = impact_df['Peak Stressed Loss'] - impact_df['Baseline Loss']
    
    n_rows = len(impact_df)
    default_color = 'white'
    
    scenario_colors = [default_color] * n_rows
    baseline_colors = [default_color] * n_rows
    peak_colors = []
    impact_colors = []
    
    for val in impact_df['Impact (Peak vs Baseline)']:
        color = '#FFC7CE' if val > 0 else '#C6EFCE'
        if val == 0:
            color = '#C6EFCE'
            
        peak_colors.append(color)
        impact_colors.append(color)

    cell_colors = [scenario_colors, baseline_colors, peak_colors, impact_colors]

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=[f'<b>{col}</b>' for col in impact_df.columns],
            line_color='darkslategray',
            fill_color='royalblue',
            align='left',
            font=dict(color='white', size=14)
        ),
        cells=dict(
            values=[impact_df[col] for col in impact_df.columns],
            line_color='darkslategray',
            fill_color=cell_colors,
            align=['left', 'right', 'right', 'right'],
            font=dict(color='darkslategray', size=12),
            format=[None, ",.0f", ",.0f", ",.0f"]
        )
    )])
    
    fig.update_layout(title='Stress Test Impact')
    return fig