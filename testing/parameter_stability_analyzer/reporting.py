# nimbus/testing/parameter_stability_analyzer/reporting.py

import pandas as pd
from IPython.display import display, HTML
from sklearn.linear_model import LinearRegression

# Explicit relative imports for intra-package usage
from .rolling_window import RollingWindowTrainer
from .coefficient_tracking import CoefficientTracker
from .distribution_drift import DistributionDriftAnalyzer
from .cusum_test import CUSUMTestAnalyzer


class StabilityReport:
    """
    Collects outputs from different analyzers (coefficients, drift metrics, CUSUM, etc.)
    and builds a unified report.
    """

    def __init__(self):
        self.sections = {}

    def add_section(self, name: str, df: pd.DataFrame):
        """Add a results DataFrame to the report under a section name."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Section data must be a pandas DataFrame")
        self.sections[name] = df

    def display_report(self, float_format: str = "{:.6f}"):
        """Render all report sections as styled HTML tables."""
        if not self.sections:
            print("⚠️ No sections added to report yet.")
            return

        display(HTML("<h2>Stability & Drift Analysis Report</h2>"))
        for name, df in self.sections.items():
            numeric_cols = df.select_dtypes(include="number").columns
            fmt_map = {col: float_format for col in numeric_cols}

            styled = (
                df.style.format(fmt_map)
                .hide(axis="index")
                .set_table_attributes("style='border:1px solid black; border-collapse:collapse;'")
                .set_table_styles([
                    {"selector": "th", "props": [
                        ("border", "1px solid black"), ("padding", "6px")]},
                    {"selector": "td", "props": [
                        ("border", "1px solid black"), ("padding", "6px")]}
                ])
            )
            display(HTML(f"<h3> {name}</h3>"))
            display(styled)

    def export_excel(self, filepath: str = "stability_report.xlsx"):
        """Export all sections to one Excel workbook."""
        with pd.ExcelWriter(filepath, engine="openpyxl") as writer:
            for name, df in self.sections.items():
                # sheet name max length = 31
                df.to_excel(writer, sheet_name=name[:30], index=False)
        print(f"✅ Report exported to {filepath}")


def generate_full_report(
    data_path: str,
    target_col: str,
    feature_cols: list,
    date_col: str = None,
    window_size: str = "30%",
    step_size: str = "10%",
    model=None,
    psi_threshold: float = None,
    csi_threshold: float = None,
    jsd_threshold: float = None
):
    """
    Run full stability + drift analysis pipeline and display unified report.
    """

    # Load dataset
    data = pd.read_csv(data_path)

    if model is None:
        model = LinearRegression()

    # Partition windows once
    trainer = RollingWindowTrainer(
        date_col=date_col,
        window_size=window_size,
        step_size=step_size,
        custom_model=model
    )
    windows = trainer.partition_windows(data)

    # ----- Coefficient stability -----
    coefficients_df = trainer.train_models_per_window(
        data=data,
        target_col=target_col,
        feature_cols=feature_cols,
        windows=windows  # ✅ pass precomputed windows
    )
    tracker = CoefficientTracker(coefficients_df)

    # ----- Drift metrics -----
    drift_results = []
    for i in range(len(windows) - 1):
        base = windows[i]
        curr = pd.concat(windows[i + 1:], ignore_index=True)
        # Initialize with custom thresholds if provided
        drift = DistributionDriftAnalyzer(
            base, curr,
            psi_threshold=psi_threshold if psi_threshold is not None else 0.1,
            csi_threshold=csi_threshold if csi_threshold is not None else 0.1,
            jsd_threshold=jsd_threshold if jsd_threshold is not None else 0.1
        )
        df_drift = drift.drift_summary_all(feature_cols)
        df_drift["Window"] = f"{i+1} vs {i+2}"
        drift_results.append(df_drift)
    drift_summary_df = pd.concat(drift_results, ignore_index=True)

    # ----- CUSUM test -----
    cusum = CUSUMTestAnalyzer(
        model=model,
        target_col=target_col,
        feature_cols=feature_cols
    )
    cusum_results = cusum.run_cusum_tests(windows)

    # ----- Build report -----
    report = StabilityReport()
    report.add_section("Coefficient Stability", coefficients_df)
    report.add_section("Drift Metrics", drift_summary_df)
    report.add_section("CUSUM Test", cusum_results)

    # Display report
    #report.display_report()

    return coefficients_df,drift_summary_df,cusum_results
