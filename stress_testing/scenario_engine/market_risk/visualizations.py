import plotly.express as px
import pandas as pd
from typing import Dict, Any

def plot_loss_by_risk_factor(engine_results: Dict[str, Any]) -> px.bar:
    loss_data = engine_results.get("loss_by_risk_factor", {})
    
    if not loss_data:
        return px.bar(title="No Data Available")
        
    df = pd.DataFrame.from_dict(loss_data, orient='index', columns=['Loss'])
    df = df.reset_index().rename(columns={'index': 'Risk Factor'})

    fig = px.bar(
        df,
        x='Risk Factor',
        y='Loss',
        title='Stress Loss by Risk Factor',
        text='Loss',
        color='Risk Factor'
    )
    fig.update_traces(texttemplate='%{text:,.2f}', textposition='outside')
    fig.update_layout(yaxis_title="P&L Loss", uniformtext_minsize=8)
    
    return fig

def plot_loss_distribution(engine_results: Dict[str, Any]) -> px.histogram:
    results_df = engine_results.get("detailed_results")
    
    if results_df is None or results_df.empty:
        return px.histogram(title="No Data Available")

    fig = px.histogram(
        results_df,
        x="P_L_Loss",
        color="Risk_Factor_ID", 
        marginal="box",
        title="Distribution of P&L Losses by Asset"
    )
    fig.update_layout(xaxis_title="P&L Loss")
    return fig

def plot_loss_by_scenario_group(engine_results: Dict[str, Any]) -> px.bar:
    results_df = engine_results.get("detailed_results")
    
    if results_df is None or results_df.empty:
        return px.bar(title="No Data Available")
    
    group_col = "CCAR_Sheet"
    if "Scenario_Group" in results_df.columns:
        group_col = "Scenario_Group"
    elif "CCAR_Sheet" not in results_df.columns:
        return px.bar(title="Grouping Column Not Found")

    loss_by_group = results_df.groupby(group_col)["P_L_Loss"].sum().reset_index()

    fig = px.bar(
        loss_by_group,
        x=group_col,
        y='P_L_Loss',
        title='Stress Loss by Scenario Group',
        text='P_L_Loss',
        color=group_col
    )
    fig.update_traces(texttemplate='%{text:,.2f}', textposition='outside')
    fig.update_layout(
        yaxis_title="P&L Loss", 
        xaxis_title="Scenario Group / Sheet"
    )
    
    return fig