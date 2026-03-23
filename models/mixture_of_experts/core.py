from __future__ import annotations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score

from .utils import ensure_1d, is_numeric, has_attr
from .psi import psi_between
from .plotting import bar_importance
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def _auc_safe(y_true, y_score) -> float:
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _rmse_safe(y_true, y_pred) -> float:
    try:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    except Exception:
        return float("nan")


def _r2_safe(y_true, y_pred) -> float:
    try:
        return float(r2_score(y_true, y_pred))
    except Exception:
        return float("nan")


def _ensure_1d(arr) -> np.ndarray:
    return ensure_1d(arr)


def _proba_or_score(model: BaseEstimator, X: pd.DataFrame, y_is_binary: bool) -> np.ndarray:
    if y_is_binary and has_attr(model, ["predict_proba"]):
        p = getattr(model, "predict_proba")(X)
        if isinstance(p, (list, tuple)):
            p = np.asarray(p)
        if p.ndim == 2 and p.shape[1] > 1:
            return _ensure_1d(p[:, 1])
        return _ensure_1d(p)
    if has_attr(model, ["predict"]):
        pred = getattr(model, "predict")(X)
        pred = _ensure_1d(pred)
        if y_is_binary:
            if np.any((pred < 0) | (pred > 1)):
                rng = pred.ptp()
                pred = (pred - pred.min()) / (rng + 1e-9)
        return pred
    if has_attr(model, ["decision_function"]):
        d = getattr(model, "decision_function")(X)
        d = _ensure_1d(d)
        return (d - d.min()) / (d.ptp() + 1e-9)
    return np.zeros(len(X), dtype=float)


class PlotTableResults:
    def __init__(self, df: pd.DataFrame, figure_registry: Optional[Dict[Tuple[str, str], go.Figure]] = None, summary: Optional[go.Figure] = None):
        self._df = df
        self._figure_registry = figure_registry or {}
        self._summary = summary

    @property
    def table(self) -> pd.DataFrame:
        return self._df.copy()

    def table_(self) -> pd.DataFrame:
        return self._df.copy()

    def plot(self, key: Optional[Tuple[str, str] | str] = None) -> go.Figure:
        if key is None or key == "summary":
            return self._summary
        if isinstance(key, str):
            key = ("summary", key)
        if key not in self._figure_registry:
            raise KeyError(f"Figure {key} not found.")
        return self._figure_registry[key]

    def get_figure_names(self) -> List[Tuple[str, str]]:
        return list(self._figure_registry.keys())


class WeaknessDetectionMoE:
    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        bins: int = 10,
        threshold: float = 0.65,
        random_state: int = 42
    ) -> None:
        self.base_estimator = base_estimator or LogisticRegression(max_iter=1000)
        self.bins = int(bins)
        self.threshold = float(threshold)
        self.random_state = int(random_state)
        self.model_: Optional[BaseEstimator] = None
        self.is_binary_: Optional[bool] = None

    def fit(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> "WeaknessDetectionMoE":
        y = _ensure_1d(y)
        self.is_binary_ = (np.issubdtype(y.dtype, np.integer) or np.array_equal(np.unique(y), [0,1]) or len(np.unique(y))==2)
        m = clone(self.base_estimator)
        m.fit(X, y)
        self.model_ = m
        return self

    def _scores(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Call fit() first.")
        return _proba_or_score(self.model_, X, y_is_binary=bool(self.is_binary_))

    def diagnose_residual_fi(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray]) -> PlotTableResults:
        y = _ensure_1d(y)
        s = self._scores(X)
        resid = np.abs(y - s) if self.is_binary_ else np.abs(y - s) / (np.std(y - s) + 1e-9)
        cutoff = np.nanquantile(resid, 0.70)
        unreliable = (resid >= cutoff).astype(int)

        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
        rf.fit(X, unreliable)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pi = permutation_importance(rf, X, unreliable, n_repeats=10, random_state=self.random_state, scoring="roc_auc")

        imp_values = np.maximum(pi.importances_mean, 0.0)
        imp_values = imp_values / (imp_values.sum() + 1e-12)
        imp = pd.DataFrame({"Feature": X.columns, "Importance": imp_values}).sort_values("Importance", ascending=False).reset_index(drop=True)
        # 🔹 ROUND TO 3 DECIMALS
        imp["Importance"] = imp["Importance"].round(3)

        fig = go.Figure(go.Bar(x=imp["Importance"], y=imp["Feature"], orientation="h"))
        fig.update_layout(title="Residual Feature Importance", xaxis_title="Importance", yaxis_title="Feature", height=520)
        return PlotTableResults(df=imp, summary=fig)

    def _compute_bins(self, s: pd.Series, y_score: np.ndarray, method: str, bins: int, precomputed: Optional[Dict[str, Iterable[float]]]) -> Tuple[np.ndarray, List[str]]:
        if precomputed is not None and s.name in precomputed:
            edges = np.asarray(list(precomputed[s.name]), dtype=float)
            if np.all(np.diff(edges) > 0):
                labels = [f"[{edges[i]:.2f}, {edges[i+1]:.2f})" for i in range(len(edges)-1)]
                return edges, labels
        v = s.to_numpy(dtype=float, copy=True)
        if method == "quantile":
            from .psi import bin_edges_quantile
            edges = bin_edges_quantile(v, bins)
        elif method in {"auto", "auto-xgb", "auto-xgb1"}:
            # simple automatic: use decision tree based thresholds
            if np.nanmin(v) == np.nanmax(v):
                edges = bin_edges_uniform(v, bins)
            else:
                X = v.reshape(-1, 1).astype(float)
                med = np.nanmedian(v)
                X[np.isnan(X)] = med
                tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=max(20, len(v)//100), random_state=0)
                tree.fit(X, (y_score > np.nanmedian(y_score)).astype(int))
                thresholds = sorted(set([t for t in tree.tree_.threshold if t > -2]))
                edges = np.array([np.nanmin(v)] + thresholds + [np.nanmax(v)], dtype=float)
                edges = np.unique(edges)
                if len(edges) - 1 > bins:
                    step = max(1, (len(edges)-1) // bins)
                    edges = edges[::step]
                    if len(edges) < 2:
                        from .psi import bin_edges_quantile
                        edges = bin_edges_quantile(v, bins)
        else:
            from .psi import bin_edges_uniform
            edges = bin_edges_uniform(v, bins)
        labels = [f"[{edges[i]:.2f}, {edges[i+1]:.2f})" for i in range(len(edges)-1)]
        return edges, labels

    def _segment_metric(self, y_true, y_score, metric: str) -> float:
        metric = metric.upper()
        if metric == "AUC":
            return _auc_safe(y_true, y_score)
        if metric == "RMSE":
            return _rmse_safe(y_true, y_score)
        if metric in {"R2", "R^2"}:
            return _r2_safe(y_true, y_score)
        return _auc_safe(y_true, y_score)

    def diagnose_slicing_accuracy(
        self,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray],
        features: Union[Sequence[str], Sequence[Sequence[str]], str],
        method: str = "uniform",
        bins: int = 10,
        metric: str = "AUC",
        threshold: Optional[float] = None,
        precomputed_bins: Optional[Dict[str, Iterable[float]]] = None,
    ) -> PlotTableResults:
        threshold = self.threshold if threshold is None else float(threshold)
        y = _ensure_1d(y)
        score = self._scores(X)

        if isinstance(features, str):
            feats = [features]
        else:
            flat = []
            for f in features:
                if isinstance(f, (list, tuple)):
                    flat.extend(list(f))
                else:
                    flat.append(f)
            feats = flat

        frames = []
        figure_registry: Dict[Tuple[str, str], go.Figure] = {}

        for feat in feats:
            s = X[feat]

            if not is_numeric(s):
                df_rows = []
                for val, idx in s.groupby(s).groups.items():
                    idx = np.asarray(list(idx))
                    y_g = y[idx]; sc_g = score[idx]
                    m = self._segment_metric(y_g, sc_g, metric)
                    df_rows.append({"Feature": feat, "Segment": str(val), "Size": len(idx), metric: m})
                df_feat = pd.DataFrame(df_rows)
                # frames.append(df_feat.rename(columns={metric: "AUC"}))
                frames.append(df_feat)

                fig = px.bar(df_feat, x="Segment", y=metric, text=metric, title=f"Slicing Accuracy Test — {feat}")
                fig.add_hline(y=threshold, line_dash="dot", line_color="red")
                fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                figure_registry[("summary", feat)] = fig
                continue

            edges, labels = self._compute_bins(s, score, method, int(bins), precomputed_bins)
            sid = np.clip(np.digitize(s.to_numpy(dtype=float), edges) - 1, 0, len(labels)-1)

            df_rows = []
            for k, lab in enumerate(labels):
                idx = np.where(sid == k)[0]
                if len(idx) == 0:
                    m = float("nan")
                else:
                    y_g = y[idx]; sc_g = score[idx]
                    m = self._segment_metric(y_g, sc_g, metric)
                df_rows.append({"Feature": feat, "Segment": lab, "Size": int(len(idx)), metric: m})
            df_feat = pd.DataFrame(df_rows)
            frames.append(df_feat)

            fig = make_subplots(rows=2, cols=1, specs=[[{"type": "xy"}],[{"type": "bar"}]], shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.7, 0.3])
            fig.add_trace(go.Scatter(x=list(range(len(labels))), y=df_feat[metric], mode="lines+markers", name=metric), row=1, col=1)
            fig.add_hline(y=threshold, line_dash="dot", line_color="red", row=1, col=1)
            fig.update_yaxes(title_text="AUC", row=1, col=1)
            fig.add_trace(go.Bar(x=list(range(len(labels))), y=df_feat["Size"], name="Counts"), row=2, col=1)
            fig.update_xaxes(title_text=feat, row=2, col=1)
            fig.update_yaxes(title_text="Counts", row=2, col=1)
            fig.update_layout(title_text="Slicing Accuracy Test")
            fig.update_xaxes(tickmode="array", tickvals=list(range(len(labels))), ticktext=labels, row=2, col=1)
            fig.update_xaxes(tickmode="array", tickvals=list(range(len(labels))), ticktext=[""]*len(labels), row=1, col=1)
            figure_registry[("summary", feat)] = fig

        out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Feature","Segment","Size","AUC"])
        # Added the indicator column
        def _status(val):
            if pd.isna(val):
                return "insufficient_data"
            return "weak" if val < threshold else "strong"

        out["Segment_Status"] = out[metric].apply(_status)

        # Round numeric values
        numeric_cols = out.select_dtypes(include=["number"]).columns
        out[numeric_cols] = out[numeric_cols].round(3)

        # --------------------------
        summary = None
        if len(feats) == 1 and ("summary", feats[0]) in figure_registry:
            summary = figure_registry[("summary", feats[0])]
            summary.update_layout(yaxis=dict(categoryorder="total ascending"))

        return PlotTableResults(df=out, figure_registry=figure_registry, summary=summary)

    def diagnose_slicing_interaction(
        self,
        X: pd.DataFrame, y: Union[pd.Series, np.ndarray],
        feature1: str, feature2: str,
        method: str = "uniform", bins: int = 10, metric: str = "AUC", threshold: float = 0.5
    ) -> PlotTableResults:
        score = self._scores(X)
        s1 = X[feature1]; s2 = X[feature2]
        if not is_numeric(s1) or not is_numeric(s2):
            raise ValueError("Both features must be numeric for interaction slicing.")
        e1, l1 = self._compute_bins(s1, score, method, bins, None)
        e2, l2 = self._compute_bins(s2, score, method, bins, None)

        i1 = np.clip(np.digitize(s1.to_numpy(dtype=float), e1)-1, 0, len(l1)-1)
        i2 = np.clip(np.digitize(s2.to_numpy(dtype=float), e2)-1, 0, len(l2)-1)

        rows = []
        for a in range(len(l1)):
            for b in range(len(l2)):
                idx = np.where((i1==a) & (i2==b))[0]
                if len(idx) == 0:
                    m = float("nan")
                else:
                    y_g = _ensure_1d(y)[idx]
                    sc_g = score[idx]
                    m = self._segment_metric(y_g, sc_g, metric)
                rows.append({
                    "Feature1": feature1, "Segment1": l1[a],
                    "Feature2": feature2, "Segment2": l2[b],
                    "Size": int(len(idx)), metric: m
                })
        df = pd.DataFrame(rows)
        pivot = df.pivot(index="Segment1", columns="Segment2", values=metric)
        fig = px.imshow(pivot, text_auto=".3f", color_continuous_scale="RdBu", origin="lower",
                        labels=dict(color=metric), title=f"Slicing {metric} Interaction: {feature1} × {feature2}")
        return PlotTableResults(df=df, summary=fig)

    def _weak_mask_from_slices(self, X: pd.DataFrame, y: Union[pd.Series, np.ndarray], features: Sequence[str], method: str, bins: int, threshold: float, metric: str) -> np.ndarray:
        r = self.diagnose_slicing_accuracy(X, y, features=features, method=method, bins=bins, metric=metric, threshold=threshold)
        score = self._scores(X)
        mask = np.zeros(len(X), dtype=bool)
        for feat in features:
            s = X[feat]
            if is_numeric(s):
                edges, labels = self._compute_bins(s, score, method, bins, None)
                seg_id = np.clip(np.digitize(s.to_numpy(dtype=float), edges) - 1, 0, len(labels)-1)
            else:
                cats = {c:i for i,c in enumerate(sorted(map(str, s.unique())))}
                seg_id = s.astype(str).map(cats).to_numpy()
            df_feat = r.table[r.table["Feature"] == feat].reset_index(drop=True)
            weak_bins = df_feat.index[df_feat[metric] < threshold].tolist()
            for wb in weak_bins:
                mask |= (seg_id == wb)
        return mask

    def data_drift_test(
        self,
        X: pd.DataFrame, y: Union[pd.Series, np.ndarray],
        features: Sequence[str],
        distance_metric: str = "PSI", psi_method: str = "uniform", psi_bins: int = 10,
        method_for_weak: str = "uniform", weak_bins: int = 10, metric: str = "AUC"
    ) -> PlotTableResults:
        if distance_metric.upper() != "PSI":
            raise NotImplementedError("Only PSI distance is implemented.")

        mask_weak = self._weak_mask_from_slices(
            X, y, features, method_for_weak, weak_bins, self.threshold, metric
        )
        weak = X.loc[mask_weak]
        rest = X.loc[~mask_weak]

        rows = []
        fig_registry: Dict[Tuple[str, str], go.Figure] = {}

        for feat in features:
            s_w = weak[feat]
            s_r = rest[feat]

            if len(s_w) == 0:
                try:
                    slice_perf = self.diagnose_slicing_accuracy(
                        X, y, features=(feat,), method=method_for_weak,
                        bins=weak_bins, metric=metric
                    ).table
                    weakest_bin = slice_perf[metric].idxmin()
                    mask_weak = self._weak_mask_from_slices(
                        X, y, features=[feat], method=method_for_weak,
                        bins=weak_bins, threshold=1.1, metric=metric
                    )
                    weak = X.loc[mask_weak]
                    rest = X.loc[~mask_weak]
                    s_w = weak[feat]
                    s_r = rest[feat]
                except Exception:
                    s_w = pd.Series([], dtype=float)

            if len(s_r) == 0:
                s_r = pd.Series([], dtype=float)

            if is_numeric(X[feat]):
                if len(s_w) == 0 or len(s_r) == 0:
                    psi = np.nan
                    rows.append({"Feature": feat, "PSI": psi})

                    fig = go.Figure()
                    if len(s_r) > 0:
                        fig.add_trace(go.Histogram(x=s_r, histnorm="probability", name="Remaining"))
                    else:
                        fig.add_trace(go.Scatter(x=[], y=[], name="Remaining"))

                    if len(s_w) > 0:
                        fig.add_trace(go.Histogram(x=s_w, histnorm="probability", name="UnReliable"))
                    else:
                        fig.add_trace(go.Scatter(x=[], y=[], name="UnReliable"))

                    fig.add_annotation(
                        text="One group empty — no PSI computed",
                        x=0.5, y=0.5, showarrow=False
                    )
                    fig.update_layout(title=f"Density Comparison — {feat}")
                    fig_registry[("density", feat)] = fig
                else:
                    psi, edges = psi_between(s_w.to_numpy(), s_r.to_numpy(),
                                             method=psi_method, bins=psi_bins)
                    rows.append({"Feature": feat, "PSI": psi})
                    hw, _ = np.histogram(s_w, bins=edges, density=True)
                    hr, _ = np.histogram(s_r, bins=edges, density=True)
                    xc = (edges[:-1] + edges[1:]) / 2
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=xc, y=hr, mode="lines", name="Remaining"))
                    fig.add_trace(go.Scatter(x=xc, y=hw, mode="lines", name="UnReliable"))
                    fig.update_layout(
                        title=f"Density Comparison (PSI = {psi:.4f}) — {feat}",
                        xaxis_title=feat, yaxis_title="Density"
                    )
                    fig_registry[("density", feat)] = fig

            else:
                vc_w = s_w.astype(str).value_counts(normalize=True) if len(s_w) > 0 else pd.Series(dtype=float)
                vc_r = s_r.astype(str).value_counts(normalize=True) if len(s_r) > 0 else pd.Series(dtype=float)

                cats = sorted(set(vc_w.index) | set(vc_r.index))
                if len(cats) == 0:
                    psi = np.nan
                    rows.append({"Feature": feat, "PSI": psi})
                    fig = go.Figure()
                    fig.add_annotation(
                        text="No data available for this feature",
                        x=0.5, y=0.5, showarrow=False
                    )
                    fig_registry[("density", feat)] = fig
                else:
                    ap = np.array([vc_w.get(c, 0.0) for c in cats]); ap = np.clip(ap, 1e-9, None)
                    bp = np.array([vc_r.get(c, 0.0) for c in cats]); bp = np.clip(bp, 1e-9, None)
                    psi = float(np.sum((ap - bp) * np.log(ap / bp)))
                    rows.append({"Feature": feat, "PSI": psi})

                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=cats, y=bp, name="Remaining"))
                    fig.add_trace(go.Bar(x=cats, y=ap, name="UnReliable"))
                    fig.update_layout(
                        title=f"Category Share Comparison (PSI Proxy) — {feat}",
                        barmode="overlay"
                    )
                    fig_registry[("density", feat)] = fig

        psi_df = pd.DataFrame(rows).sort_values("PSI", ascending=False).reset_index(drop=True)
        # 🔹 ROUND PSI TO 3 DECIMALS
        psi_df["PSI"] = psi_df["PSI"].round(3)
        summary = px.bar(psi_df.iloc[::-1], x="PSI", y="Feature", orientation="h", title="PSI")

        return PlotTableResults(df=psi_df, figure_registry=fig_registry, summary=summary)
