import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)

def compute_metric(metric_name, y_true, y_pred, y_proba=None):
    metric_name = metric_name.lower()
    try:
        if metric_name == "accuracy":
            return accuracy_score(y_true, y_pred)
        elif metric_name == "precision":
            return precision_score(y_true, y_pred)
        elif metric_name == "recall":
            return recall_score(y_true, y_pred)
        elif metric_name == "f1":
            return f1_score(y_true, y_pred)
        elif metric_name == "roc_auc":
            if y_proba is None:
                raise ValueError("ROC AUC requires predict_proba")
            return roc_auc_score(y_true, y_proba)
        elif metric_name == "mae":
            return mean_absolute_error(y_true, y_pred)
        elif metric_name == "mse":
            return mean_squared_error(y_true, y_pred)
        elif metric_name == "rmse":
            return np.sqrt(mean_squared_error(y_true, y_pred))
        elif metric_name == "r2":
            return r2_score(y_true, y_pred)
        else:
            raise ValueError(f"Unsupported metric: {metric_name}")
    except Exception as e:
        print(f"Error computing {metric_name}: {str(e)}")
        return np.nan
