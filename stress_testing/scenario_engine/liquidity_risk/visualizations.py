import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, Any, List, Optional

def plot_lcr_gauge(lcr_ratio: float, title: str = "Liquidity Coverage Ratio") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = lcr_ratio,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 1.0},
        gauge = {
            'axis': {'range': [None, max(2.0, lcr_ratio * 1.2)]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 1.0], 'color': "lightgray"},
                {'range': [1.0, 1.2], 'color': "yellow"},
                {'range': [1.2, max(2.0, lcr_ratio * 1.2)], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 1.0
            }
        }
    ))
    fig.update_layout(font={'color': "darkblue", 'family': "Arial"}, height=400)
    return fig

def plot_nsfr_gauge(nsfr_ratio: float, title: str = "Net Stable Funding Ratio") -> go.Figure:
    safe_ratio = nsfr_ratio if isinstance(nsfr_ratio, (int, float)) else 0
    axis_range = max(1.5, safe_ratio * 1.2)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=safe_ratio,
        delta={'reference': 1.0},
        title={'text': title},
        gauge={
            'axis': {'range': [None, axis_range]},
            'bar': {'color': "darkgreen"},
            'steps': [
                {'range': [0, 0.8], 'color': "lightgray"},
                {'range': [0.8, 1.0], 'color': "yellow"},
                {'range': [1.0, axis_range], 'color': "green"}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'value': 1.0}
        }
    ))
    return fig



def plot_lcr_summary_charts(results_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('LCR Ratio by Scenario', 'HQLA Components')
    )
    
    fig.add_trace(
        go.Bar(
            x=results_df['Scenario'],
            y=results_df['LCR_Ratio'],
            name='LCR Ratio',
            marker_color=['red' if x < 1.0 else 'green' for x in results_df['LCR_Ratio']]
        ),
        row=1, col=1
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="red", 
                  annotation_text="Regulatory Minimum (100%)", row=1, col=1)
    
    fig.add_trace(
        go.Bar(
            x=results_df['Scenario'],
            y=results_df['Total_HQLA'],
            name='Total HQLA',
            marker_color='blue'
        ),
        row=1, col=2
    )
    
    fig.update_layout(height=450, showlegend=True, title_text="LCR Summary: Ratio and HQLA Stock", title_x=0.5)
    fig.update_yaxes(title_text="LCR Ratio", tickformat='.0%', row=1, col=1)
    fig.update_yaxes(title_text="Amount in AED", row=1, col=2)
    return fig


def plot_lcr_cash_flows(results_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    
    fig.add_trace(
        go.Bar(
            x=results_df['Scenario'],
            y=results_df['Total_Outflows'],
            name='Total Outflows',
            marker_color='red'
        )
    )
    fig.add_trace(
        go.Bar(
            x=results_df['Scenario'],
            y=results_df['Total_Inflows'],
            name='Total Inflows',
            marker_color='green'
        )
    )
    
    fig.update_layout(
        barmode='group',
        height=450,
        title_text="Cash Flows Under Stress",
        title_x=0.5,
        yaxis_title="Amount in AED"
    )
    return fig


def plot_lcr_hqla_breakdown(results_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=results_df['Scenario'], y=results_df['HQLA_Level_1'],
        name='Level 1', marker_color='darkblue'
    ))
    fig.add_trace(go.Bar(
        x=results_df['Scenario'], y=results_df['HQLA_Level_2A'],
        name='Level 2A', marker_color='blue'
    ))
    fig.add_trace(go.Bar(
        x=results_df['Scenario'], y=results_df['HQLA_Level_2B'],
        name='Level 2B', marker_color='lightblue'
    ))
    
    fig.update_layout(
        barmode='stack', height=450,
        title_text="HQLA Level Breakdown Under Stress", title_x=0.5,
        yaxis_title="Amount in AED"
    )
    return fig


def plot_stacked_cash_flows(results_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Stressed Outflows by Scenario', 'Stressed Inflows by Scenario')
    )
    
    outflow_cols = sorted([col for col in results_df.columns if col.startswith('OUT_')])
    inflow_cols = sorted([col for col in results_df.columns if col.startswith('IN_')])
    colors = px.colors.qualitative.Plotly
    
    for i, col in enumerate(outflow_cols):
        fig.add_trace(go.Bar(
            x=results_df['Scenario'], y=results_df[col],
            name=col.replace('OUT_', '').replace('_', ' '),
            marker_color=colors[i % len(colors)]
        ), row=1, col=1)
        
    for i, col in enumerate(inflow_cols):
        fig.add_trace(go.Bar(
            x=results_df['Scenario'], y=results_df[col],
            name=col.replace('IN_', '').replace('_', ' '),
            marker_color=colors[i % len(colors)]
        ), row=1, col=2)
    
    fig.update_layout(
        barmode='stack', height=500,
        title_text="Detailed Cash Flow Composition Under Stress", title_x=0.5
    )
    return fig


def plot_lcr_summary_table(lcr_results: pd.DataFrame) -> go.Figure:
    summary_table = lcr_results[['Scenario', 'Total_HQLA', 'Net_Outflows', 'LCR_Ratio']].copy()
    
    summary_table['LCR (%)'] = (summary_table['LCR_Ratio'] * 100).map('{:,.2f}%'.format)
    summary_table['Total HQLA'] = summary_table['Total_HQLA'].map('{:,.0f} AED'.format)
    summary_table['Total Net Cash Outflows'] = summary_table['Net_Outflows'].map('{:,.0f} AED'.format)
    
    fig_table = go.Figure(data=[go.Table(
        header=dict(values=['Scenario ID', 'Total HQLA', 'Total Net Cash Outflows', 'LCR (%)'],
                    fill_color='#EEDC82', align='left',
                    font=dict(color='black', size=12), height=30),
        cells=dict(values=[summary_table['Scenario'], 
                           summary_table['Total HQLA'], 
                           summary_table['Total Net Cash Outflows'], 
                           summary_table['LCR (%)']],
                   fill_color='#F0F8FF', align='left',
                   font=dict(color='black', size=11), height=30)
    )])
    
    fig_table.update_layout(title_text="LCR Scenario Stress Test Results", height=400)
    return fig_table


def plot_lcr_percent_trend(lcr_results: pd.DataFrame) -> go.Figure:
    fig_lcr_percent = px.bar(
        lcr_results, x='Scenario', y='LCR_Ratio',
        title='Change in LCR % across Scenarios',
        labels={'LCR_Ratio': 'LCR (%)', 'Scenario': 'Scenario ID'},
        text_auto='.2%'
    )
    fig_lcr_percent.update_yaxes(tickformat=',.0%')
    fig_lcr_percent.add_hline(y=1.0, line_dash="dash", line_color="red", 
                          annotation_text="Regulatory Minimum (100%)")
    return fig_lcr_percent


def plot_lcr_grouped_bar(lcr_results: pd.DataFrame) -> go.Figure:
    plot_data = lcr_results.melt(
        id_vars=['Scenario'], value_vars=['Total_HQLA', 'Net_Outflows'],
        var_name='Category', value_name='Amount (in AED)'
    )
    fig_grouped_bar = px.bar(
        plot_data, x='Scenario', y='Amount (in AED)', color='Category',
        barmode='group', title='LCR Scenarios vs Categories (HQLA vs. Net Cash Outflows)',
        text_auto=True
    )
    fig_grouped_bar.update_yaxes(title_text='Amount in AED')
    fig_grouped_bar.update_traces(texttemplate='%{value:,.2s}')
    return fig_grouped_bar

def plot_asf_pie(asf_breakdown: Dict[str, Any]) -> go.Figure:
    labels = []
    values = []
    for k, v in asf_breakdown.items():
        if isinstance(v, dict) and 'adjusted_asf' in v:
            labels.append(k)
            values.append(v['adjusted_asf'])
            
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, name="ASF",
        textinfo='percent', hoverinfo='label+percent+value',
    )])
    
    fig.update_layout(
        height=500, title_text="Available Stable Funding (ASF) Breakdown", title_x=0.5,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
    )
    fig.update_traces(textposition='inside', textfont_size=14)
    return fig


def plot_rsf_pie(rsf_breakdown: Dict[str, Any]) -> go.Figure:
    labels = []
    values = []
    for k, v in rsf_breakdown.items():
        if isinstance(v, dict) and 'adjusted_rsf' in v:
            clean_label = (k[:40] + '...') if len(k) > 40 else k
            labels.append(clean_label)
            values.append(v['adjusted_rsf'])
            
    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, name="RSF",
        textinfo='percent', hoverinfo='label+percent+value'
    )])
    
    fig.update_layout(
        height=600, title_text="Required Stable Funding (RSF) Breakdown", title_x=0.5,
        showlegend=True, legend_title_text='RSF Categories'
    )
    fig.update_traces(
        textposition='inside', 
        textfont=dict(color='white', size=12, family='Arial, bold')
    )
    return fig


def plot_nsfr_summary_table(nsfr_result: Dict[str, Any]) -> go.Figure:
    nsfr_ratio = nsfr_result.get('nsfr_ratio', 0)
    total_asf = nsfr_result.get('total_asf', 0)
    total_rsf = nsfr_result.get('total_rsf', 0)
    
    status = "COMPLIANT" if nsfr_ratio >= 1.0 else "NON-COMPLIANT"
    
    data = {
        'Metric': ['NSFR Ratio', 'Total Available Stable Funding (ASF)', 'Total Required Stable Funding (RSF)', 'Regulatory Compliance'],
        'Value': [
            f"{nsfr_ratio:.2%}",
            f"{total_asf:,.0f} AED",
            f"{total_rsf:,.0f} AED",
            status
        ]
    }
    
    fig = go.Figure(data=[go.Table(
        header=dict(values=['Metric', 'Value'],
                    fill_color='#0047AB', align='left',
                    font=dict(color='white', size=12), height=30),
        cells=dict(values=[data['Metric'], data['Value']],
                   fill_color='#F0F8FF', align='left',
                   font=dict(color='black', size=11), height=30)
    )])
    
    fig.update_layout(title_text="NSFR - Baseline Results", height=300)
    return fig


def plot_asf_breakdown_table(asf_breakdown: Dict[str, Any]) -> go.Figure:
    categories = []
    gross_balances = []
    asf_weights = []
    adjusted_asfs = []
    
    for k, v in asf_breakdown.items():
        if isinstance(v, dict):
            categories.append(k)
            gross_balances.append(f"{v.get('gross_balance', 0):,.0f} AED")
            asf_weights.append(f"{v.get('asf_weight', 0):.0%}")
            adjusted_asfs.append(f"{v.get('adjusted_asf', 0):,.0f} AED")

    fig = go.Figure(data=[go.Table(
        header=dict(values=['ASF Category', 'Gross Balance', 'ASF Weight', 'Adjusted ASF'],
                    fill_color='#3D9140', align='left',
                    font=dict(color='white', size=12), height=30),
        cells=dict(values=[categories, gross_balances, asf_weights, adjusted_asfs],
                   fill_color='#F0F8FF', align=['left', 'right', 'right', 'right'],
                   font=dict(color='black', size=11), height=30)
    )])
    
    fig.update_layout(title_text="Available Stable Funding (ASF) Breakdown", height=400)
    return fig


def plot_rsf_breakdown_table(rsf_breakdown: Dict[str, Any]) -> go.Figure:
    categories = []
    gross_balances = []
    rsf_weights = []
    adjusted_rsfs = []
    
    for k, v in rsf_breakdown.items():
        if isinstance(v, dict):
            categories.append(k)
            gross_balances.append(f"{v.get('gross_balance', 0):,.0f} AED")
            rsf_weights.append(f"{v.get('rsf_weight', 0):.0%}")
            adjusted_rsfs.append(f"{v.get('adjusted_rsf', 0):,.0f} AED")

    fig = go.Figure(data=[go.Table(
        header=dict(values=['RSF Category', 'Gross Balance', 'RSF Weight', 'Adjusted RSF'],
                    fill_color='#C41E3A', align='left',
                    font=dict(color='white', size=12), height=30),
        cells=dict(values=[categories, gross_balances, rsf_weights, adjusted_rsfs],
                   fill_color='#F0F8FF', align=['left', 'right', 'right', 'right'],
                   font=dict(color='black', size=11), height=30)
    )])
    
    fig.update_layout(title_text="Required Stable Funding (RSF) Breakdown", height=600)
    return fig


def plot_comprehensive_summary_table(comprehensive_results: Dict[str, Any]) -> go.Figure:
    lcr_results_df = comprehensive_results.get('lcr_results')
    nsfr_result = comprehensive_results.get('nsfr_result', {})
    nsfr_ratio_val = nsfr_result.get('nsfr_ratio')
    
    metrics = []
    results = []
    
    lcr_risk_levels = []
    color_map = {
        "HIGH": '#FFDADA',      
        "MODERATE": '#FFFACD', 
        "LOW": '#D9F7E1',       
        "ERROR": '#E0E0E0',     
        "DEFAULT": '#F0F8FF'   
    }

    base_fill_colors = [['#F0F8FF', '#F8F8F8'] * 50] 
    
    result_cell_colors = []
    
    if lcr_results_df is not None and not lcr_results_df.empty:
        for _, row in lcr_results_df.iterrows():
            scenario_name = row['Scenario']
            lcr_ratio = row['LCR_Ratio']
            
            metrics.append(f"LCR ({scenario_name})")
            results.append(f"{lcr_ratio:.2%}")
            
            if lcr_ratio >= 1.2:
                risk_key = "LOW"
            elif lcr_ratio >= 1.0:
                risk_key = "MODERATE"
            else:
                risk_key = "HIGH"
            
            lcr_risk_levels.append(risk_key)
            
            metrics.append(f"LCR Risk ({scenario_name})")
            results.append(risk_key)
            
            result_cell_colors.extend([color_map["DEFAULT"], color_map[risk_key]])
            
    else:
        metrics.append("LCR Analysis")
        results.append("ERROR: No LCR results found.")
        lcr_risk_levels.append("HIGH")
        result_cell_colors.extend([color_map["DEFAULT"], color_map["ERROR"]])

    metrics.append("NSFR Analysis")
    results.append("---")
    result_cell_colors.extend([color_map["DEFAULT"], color_map["DEFAULT"]])

    nsfr_ratio_str = "UNKNOWN"
    nsfr_risk_key = "UNKNOWN"
    if nsfr_ratio_val is not None:
        nsfr_ratio_str = f"{nsfr_ratio_val:.2%}"
        if nsfr_ratio_val >= 1.1: nsfr_risk_key = "LOW"
        elif nsfr_ratio_val >= 1.0: nsfr_risk_key = "MODERATE"
        else: nsfr_risk_key = "HIGH"
    
    metrics.extend(['NSFR Ratio', 'NSFR Risk Level'])
    results.extend([nsfr_ratio_str, nsfr_risk_key])
    
    result_cell_colors.extend([color_map["DEFAULT"], color_map.get(nsfr_risk_key, color_map["DEFAULT"])])

    metrics.append("Overall Risk")
    results.append("---")
    result_cell_colors.extend([color_map["DEFAULT"], color_map["DEFAULT"]])

    overall_risk_key = "LOW"
    if "HIGH" in lcr_risk_levels or nsfr_risk_key == "HIGH":
        overall_risk_key = "HIGH"
    elif "MODERATE" in lcr_risk_levels or nsfr_risk_key == "MODERATE":
        overall_risk_key = "MODERATE"

    metrics.append('Overall Liquidity Risk')
    results.append(overall_risk_key)
    result_cell_colors.extend([color_map["DEFAULT"], color_map[overall_risk_key]])

    
    metrics_column_colors = base_fill_colors[0][:len(metrics)]
    
    combined_fill_colors = [metrics_column_colors, result_cell_colors]
    
    fig = go.Figure(data=[go.Table(
        header=dict(values=['Analysis', 'Result'],
                    fill_color='#4169E1', align='left',
                    font=dict(color='white', size=14), height=40),
        cells=dict(values=[metrics, results],
                   # Apply the custom color array
                   fill_color=combined_fill_colors, 
                   align='left',
                   font=dict(color='black', size=12), height=30)
    )])
    
    table_height = (len(metrics) * 30) + 100 
    fig.update_layout(title_text="LIQUIDITY RISK ANALYSIS BREAKDOWN", height=table_height)
    return fig

def render_full_liquidity_dashboard(lcr_results: pd.DataFrame, nsfr_results: Dict[str, Any]):
    print("\nLCR SUMMARY CHARTS")
    plot_lcr_summary_charts(lcr_results).show()
    
    print("\nSTACKED CASH FLOWS")
    plot_stacked_cash_flows(lcr_results).show()
    
    print("\nLCR GAUGE")
    base_lcr_row = lcr_results[lcr_results['Scenario'].str.contains('Base', case=False)]
    if not base_lcr_row.empty:
        base_lcr = base_lcr_row.iloc[0]['LCR_Ratio']
        plot_lcr_gauge(base_lcr).show()
    
    print("\nLCR CASH FLOWS")
    plot_lcr_cash_flows(lcr_results).show()
    
    print("\nHQLA BREAKDOWN")
    plot_lcr_hqla_breakdown(lcr_results).show()
    
    print("\nLCR TREND")
    plot_lcr_percent_trend(lcr_results).show()
    
    print("\nLCR SUMMARY TABLE")
    plot_lcr_summary_table(lcr_results).show()
    
    nsfr_ratio = nsfr_results.get('nsfr_ratio')
    
    if nsfr_ratio is not None and nsfr_ratio > 0:
        print("\nNSFR GAUGE")
        plot_nsfr_gauge(nsfr_ratio).show()
        
        print("\nASF PIE CHART")
        plot_asf_pie(nsfr_results.get('asf_breakdown', {})).show()
        
        print("\nRSF PIE CHART")
        plot_rsf_pie(nsfr_results.get('rsf_breakdown', {})).show()
        
        print("\nASF BREAKDOWN TABLE")
        plot_asf_breakdown_table(nsfr_results.get('asf_breakdown', {})).show()
        
        print("\nRSF BREAKDOWN TABLE")
        plot_rsf_breakdown_table(nsfr_results.get('rsf_breakdown', {})).show()

    print("\nNSFR SUMMARY TABLE")
    plot_nsfr_summary_table(nsfr_results).show()

    comprehensive_results = {
        'lcr_results': lcr_results,
        'nsfr_result': nsfr_results
    }
    print("\nLIQUIDITY RISK ANALYSIS SUMMARY TABLE")
    plot_comprehensive_summary_table(comprehensive_results).show()