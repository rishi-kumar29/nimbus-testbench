import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score


def error_aware_clustering(X, y, preds, max_samples=250, random_state=123, k_grid=range(4,8)):
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X), size=min(max_samples, len(X)), replace=False)

    Xs, ys, ps = X[idx], y[idx], preds[idx]
    residuals = abs(ps - ys)

    rf = RandomForestRegressor(
        n_estimators=40,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(Xs, residuals)
    leaves = rf.apply(Xs)

    n, T = leaves.shape
    P = np.zeros((n, n))

    for t in range(T):
        ids = leaves[:, t]
        order = np.argsort(ids, kind="mergesort")
        split = np.where(np.diff(ids[order]) != 0)[0] + 1
        for grp in np.split(order, split):
            if len(grp) > 1:
                P[np.ix_(grp, grp)] += 1.0

    P /= T
    np.fill_diagonal(P, 1.0)
    D = (1.0 - P) ** 0.5

    best_sil, best_labels, best_k = -1e9, None, None
    for K in k_grid:
        try:
            labels = SpectralClustering(
                n_clusters=K,
                affinity="precomputed",
                assign_labels="kmeans",
                n_init=5,
                random_state=42,
            ).fit_predict(P)
            sil = silhouette_score(D, labels, metric="precomputed")
            if sil > best_sil:
                best_sil, best_labels, best_k = sil, labels, K
        except Exception:
            continue

    if best_labels is None:
        raise RuntimeError("Spectral clustering failed")

    return idx, best_labels, best_k, best_sil
