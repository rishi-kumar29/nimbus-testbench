import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ..algorithms.preprocessing import DisparateImpactRemover
from ..metrics import BinaryLabelDatasetMetric

def plot_disparate_impact_sensitivity(dataset, privileged_groups, unprivileged_groups, repair_steps=11):
    """
    Runs a sensitivity analysis to see how Disparate Impact improves as
    Repair Level increases from 0.0 to 1.0.

    Args:
        dataset (StandardDataset): The original dataset.
        privileged_groups (list): e.g. [{'group': 'Group A'}]
        unprivileged_groups (list): e.g. [{'group': 'Group B'}]
        repair_steps (int): Number of steps between 0 and 1. Default 11.

    Returns:
        plotly.graph_objects.Figure
    """
    
    levels = np.linspace(0, 1, repair_steps)
    di_scores = []
    
    print(f"Running Sensitivity Analysis on {repair_steps} repair levels...")
    
    def get_X_y(ds):
        numeric_indices = [i for i, name in enumerate(ds.feature_names) 
                           if name not in ds.protected_attribute_names]
        X = ds.features[:, numeric_indices]
        y = ds.labels.ravel()
        return X, y

    for level in tqdm(levels):
        try:
            DIR = DisparateImpactRemover(repair_level=level)
            dataset_repaired = DIR.fit_transform(dataset)
            
            X, y = get_X_y(dataset_repaired)
            
            if X.shape[0] == 0:
                di_scores.append(0.0)
                continue

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            model = LogisticRegression(solver='liblinear', random_state=42)
            model.fit(X_scaled, y)
            
            probs = model.predict_proba(X_scaled)[:, 1]
            dynamic_threshold = np.median(probs)
            y_pred = (probs >= dynamic_threshold).astype(int)
            
            dataset_pred = dataset_repaired.copy()
            dataset_pred.labels = y_pred.reshape(-1, 1)
            
            metric = BinaryLabelDatasetMetric(
                dataset_pred, 
                privileged_groups=privileged_groups, 
                unprivileged_groups=unprivileged_groups
            )
            
            di = metric.disparate_impact()
            
            if np.isnan(di): 
                di = 0.0
                
            di_scores.append(di)
            
        except Exception as e:
            print(f"Warning: Error at level {level:.1f}: {e}")
            di_scores.append(0.0)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=levels, y=di_scores, 
        mode='lines+markers', name='Disparate Impact',
        marker=dict(size=8, color='blue'), line=dict(width=2)
    ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0.8, 0.8], mode='lines', name='80% Rule (Min)',
        line=dict(color='red', dash='dash')
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[1, 1], mode='lines', name='Perfect Fairness',
        line=dict(color='green', dash='solid')
    ))

    fig.update_layout(
        title="<b>Sensitivity Analysis:</b> Fairness vs. Data Repair",
        xaxis_title="Repair Level (Geometric Repair)",
        yaxis_title="Disparate Impact",
        yaxis=dict(range=[0.0, 1.2]),
        template="plotly_white"
    )
    
    return fig