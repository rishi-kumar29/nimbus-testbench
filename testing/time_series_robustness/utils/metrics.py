import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def compute_metrics(y_true, y_pred, n_features=1, metrics=None):
    """Compute evaluation metrics for time series, safely handling NaNs."""
    if metrics is None:
        metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
    
    results = {}
    
    # Convert to numpy arrays (force float dtype)
    if hasattr(y_true, 'to_numpy'):
        y_true = y_true.to_numpy(dtype=float, na_value=np.nan)
    else:
        y_true = np.array(y_true, dtype=float)
    
    y_pred = np.array(y_pred, dtype=float)
    
    # Remove NaNs from both
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    
    if len(y_true) == 0:
        return {m: np.nan for m in metrics}
    
    n = len(y_true)
    p = n_features
    
    # Core metrics calculation
    if 'mae' in metrics:
        results['mae'] = mean_absolute_error(y_true, y_pred)
    if 'mse' in metrics:
        results['mse'] = mean_squared_error(y_true, y_pred)
    if 'rmse' in metrics:
        results['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
    if 'r2' in metrics:
        results['r2'] = r2_score(y_true, y_pred)
    if 'mape' in metrics:
        epsilon = np.finfo(float).eps
        with np.errstate(divide='ignore', invalid='ignore'):
            results['mape'] = np.nanmean(
                np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), epsilon))
            ) * 100
    if 'adj_r2' in metrics:
        r2 = results.get('r2', r2_score(y_true, y_pred))
        results['adj_r2'] = (
            1 - (1 - r2) * (n - 1) / (n - p - 1)
            if n > p + 1 else np.nan
        )
    
    return results