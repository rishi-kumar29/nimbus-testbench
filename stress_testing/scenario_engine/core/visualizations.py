import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Any

def create_plotly_table(df_in: pd.DataFrame, title: str):
    
    df = df_in.copy()
    
    if not isinstance(df.index, pd.RangeIndex):
        index_name = df.index.name if df.index.name else 'index'
        df = df.reset_index()
    
    header_values = list(df.columns)
    cell_values = []
    
    for col in df.columns:
        col_data = df[col]
        
        if pd.api.types.is_numeric_dtype(col_data):
            cell_values.append([val if pd.notna(val) else None for val in col_data.tolist()])
        else:
            cell_values.append([
                '' if (pd.isna(val) or 
                       str(val).strip() == '' or 
                       str(val).strip().lower() in ['nan', 'none', 'nat']) 
                else str(val).strip()
                for val in col_data.tolist()
            ])
    
    formats = []
    for col in df.columns:
        col_data = df[col]
        if pd.api.types.is_numeric_dtype(col_data):
            if pd.api.types.is_integer_dtype(col_data):
                formats.append(',.0f')
            else:
                formats.append(',.2f')
        else:
            formats.append(None)
    
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_values,
            fill_color='#1f77b4',
            font=dict(color='white', size=12),
            align='left',
            height=30
        ),
        cells=dict(
            values=cell_values,
            fill_color='#F5F5F5',
            align='left',
            height=30,
            format=formats
        )
    )])
    
    fig.update_layout(
        title=f'<b>{title}</b>',
        title_x=0.5,
        margin=dict(l=10, r=10, t=50, b=10)
    )
    return fig