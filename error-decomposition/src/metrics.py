import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


def per_cluster_statistics(y, preds, labels):
    rows = []
    n = len(y)

    for k in sorted(set(labels)):
        m = labels == k
        yk, fk = y[m], preds[m]

        rows.append({
            "cluster": int(k),
            "n": len(yk),
            "w": len(yk) / n,
            "y_mean": yk.mean(),
            "f_mean": fk.mean(),
            "var_y": yk.var(ddof=0),
            "var_f": fk.var(ddof=0),
            "cov": np.cov(fk, yk, ddof=0)[0, 1] if len(yk) > 1 else 0.0,
            "mse": mean_squared_error(yk, fk),
        })

    return pd.DataFrame(rows)
