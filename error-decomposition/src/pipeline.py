import numpy as np
import os
import webbrowser
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from .config import *
from .data_loader import load_data
from .preprocessing import infer_target_column, prepare_numeric_features
from .modeling import train_classification_model, build_monotone_constraints
from .clustering import error_aware_clustering
from .metrics import per_cluster_statistics
from .visualization import (
    plot_mse_decomposition_plotly,
    plot_roc_curve_plotly,
)


def run_pipeline():
    df = load_data(DATA_PATH)
    target = infer_target_column(df)

    X, _ = prepare_numeric_features(df, target, MAX_FEATURES)
    y = df[target].values

    Xs = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xs,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    mono = build_monotone_constraints(X_tr.shape[1], MONOTONE_CONSTRAINTS)
    model = train_classification_model(X_tr, y_tr, MODEL_NAME, mono)

    preds = model.predict_proba(X_te)[:, 1]

    roc_auc = roc_auc_score(y_te, preds)

    idx, labels, k, sil = error_aware_clustering(
        X_te, y_te, preds, random_state=CLUSTER_RANDOM_STATE
    )

    stats = per_cluster_statistics(y_te[idx], preds[idx], labels)

    table_path = OUTPUT_TABLE_DIR / "xgb_cluster_full_components.csv"
    stats.to_csv(table_path, index=False)

    mse_path = OUTPUT_FIGURE_DIR / "mse_decomposition.html"
    roc_path = OUTPUT_FIGURE_DIR / "roc_curve.html"

    plot_mse_decomposition_plotly(stats, mse_path)
    plot_roc_curve_plotly(y_te, preds, roc_path)

    summary_df = pd.DataFrame([{
        "Model": MODEL_NAME,
        "Task": TASK_TYPE,
        "ROC_AUC": roc_auc,
        "Best_K": k,
        "Silhouette": sil,
        "Num_Clusters": len(set(labels)),
        "Samples_Clustered": len(idx),
    }])

    summary_df.to_csv(
        OUTPUT_TABLE_DIR / "results_summary.csv",
        index=False
    )

    print("\n============================================================")
    print("MODEL & CLUSTERING SUMMARY (CLASSIFICATION)")
    print("============================================================")
    print(f"Model used        : {MODEL_NAME}")
    print(f"ROC-AUC           : {roc_auc:.4f}")
    print(f"Best K            : {k}")
    print(f"Silhouette Score  : {sil:.4f}")
    print(f"Num Clusters      : {len(set(labels))}")
    print(f"Samples Clustered : {len(idx)}")
    print("============================================================\n")

    webbrowser.open("file://" + os.path.abspath(mse_path))
    webbrowser.open("file://" + os.path.abspath(roc_path))
