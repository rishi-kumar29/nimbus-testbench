from typing import Dict
import pandas as pd
import plotly.express as px
from .core import WeaknessDetectionMoE, PlotTableResults


class WeaknessComparison:
    def __init__(self, models: Dict[str, WeaknessDetectionMoE]):
        self.models = models

    def compare_slicing_accuracy(self, X, y, features, method="uniform", bins=10, metric="AUC", threshold=0.65) -> PlotTableResults:
        frames, figure_registry = [], {}
        for name, wd in self.models.items():
            res = wd.diagnose_slicing_accuracy(X, y, features=features, method=method, bins=bins, metric=metric, threshold=threshold)
            df = res.table.copy(); df["Model"] = name; frames.append(df)
            for k, fig in res._figure_registry.items(): figure_registry[(name,) + k] = fig
        out = pd.concat(frames, ignore_index=True)
        summary = px.bar(out, x="Segment", y=metric, color="Model", barmode="group", facet_row="Feature", title=f"Model Comparison — {metric} by Slice")
        summary.add_hline(y=threshold, line_dash="dot", line_color="red")
        summary.update_layout(yaxis=dict(categoryorder="total ascending"))

        return PlotTableResults(df=out, figure_registry=figure_registry, summary=summary)

    def compare_residual_fi(self, X, y) -> PlotTableResults:
        frames, figure_registry = [], {}
        for name, wd in self.models.items():
            res = wd.diagnose_residual_fi(X, y)
            df = res.table.copy()
            df["Model"] = name
            frames.append(df)
            figure_registry[(name, "residual_fi")] = res.plot()
        out = pd.concat(frames, ignore_index=True)
        summary = px.bar(
            out, x="Importance", y="Feature", color="Model",
            barmode="group", title="Residual Feature Importance Comparison", orientation="h"
        )
        summary.update_layout(yaxis=dict(categoryorder="total ascending"))

        return PlotTableResults(df=out, figure_registry=figure_registry, summary=summary)

    def compare_data_drift(self, X, y, features, distance_metric="PSI", psi_method="uniform", psi_bins=10, method_for_weak="uniform", weak_bins=10, metric="AUC") -> PlotTableResults:
        frames, figure_registry = [], {}
        for name, wd in self.models.items():
            res = wd.data_drift_test(X, y, features=features, distance_metric=distance_metric, psi_method=psi_method, psi_bins=psi_bins, method_for_weak=method_for_weak, weak_bins=weak_bins, metric=metric)
            df = res.table.copy(); df["Model"] = name; frames.append(df)
            for k, fig in res._figure_registry.items(): figure_registry[(name,) + k] = fig
        out = pd.concat(frames, ignore_index=True)
        summary = px.bar(out, x="PSI", y="Feature", color="Model", barmode="group", title="Data Drift (PSI) Comparison", orientation="h")
        summary.update_layout(yaxis=dict(categoryorder="total ascending"))

        return PlotTableResults(df=out, figure_registry=figure_registry, summary=summary)
