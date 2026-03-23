from __future__ import annotations

from typing import Optional, Dict, Any, List, Set
import pandas as pd
from . import calculators
from .mapping_config import CreditPortfolioConfig, CreditModelConfig


class CreditStressTester:
    def __init__(self,
                 portfolio_config: CreditPortfolioConfig,
                 model_config: CreditModelConfig):

        self.portfolio_config = portfolio_config
        self.model_config = model_config

        self._prepared_models: List[Dict[str, Any]] = []

        self.date_col: Optional[str] = None

        print("CreditStressTester initialized.")


    def _find_date_column(self, df: pd.DataFrame) -> Optional[str]:
        candidates = [c for c in df.columns if str(c).lower() in ("date", "period", "quarter", "qtr", "time")]
        if candidates:
            return candidates[0]

        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                return c

        for c in df.columns:
            if "date" in str(c).lower():
                return c

        return None

    def _ensure_datetime_index(self, scenario_df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        df = scenario_df.copy()

        if pd.api.types.is_datetime64_any_dtype(df[date_col]):
            return df

        sample_vals = df[date_col].dropna().astype(str).head(10).tolist()
        looks_like_quarter = all(
            any(tok.upper().startswith("Q") for tok in val.replace(" ", "").split("Q")[1:]) if "Q" in val.upper() else False
            for val in sample_vals if val and "nan" not in val.lower()
        ) if sample_vals else False

        def try_quarter_conversion(vals):
            try:
                df[date_col] = df[date_col].astype(str).apply(lambda q: pd.Period(q.replace(" ", ""), freq="Q").to_timestamp(how="end"))
                return True
            except Exception:
                return False

        if any("q" in str(v).lower() for v in sample_vals):
            if try_quarter_conversion(sample_vals):
                df[date_col] = scenario_df[date_col].astype(str).apply(lambda q: pd.Period(q.replace(" ", ""), freq="Q").to_timestamp(how="end"))
                return df

        try:
            df[date_col] = pd.to_datetime(df[date_col], infer_datetime_format=True, errors="raise")
            return df
        except Exception:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            return df

    def _prepare_model_list(self, mapping_df: pd.DataFrame) -> None:

        seg_col = self.model_config.segment_col
        param_col = self.model_config.param_col
        driver_col = self.model_config.driver_col
        coeff_col = self.model_config.coeff_col
        int_col = self.model_config.intercept_col

        missing_cols = [c for c in (seg_col, param_col, driver_col, coeff_col, int_col) if c not in mapping_df.columns]
        if missing_cols:
            raise ValueError(f"Mapping DataFrame is missing required columns: {missing_cols}")

        models = []
        for _, row in mapping_df.iterrows():
            coeff = row.get(coeff_col)
            intercept = row.get(int_col)
            try:
                coeff = float(coeff) if pd.notna(coeff) and coeff != "" else float(0.0)
            except Exception:
                coeff = float(0.0)
            try:
                intercept = float(intercept) if pd.notna(intercept) and intercept != "" else float(0.0)
            except Exception:
                intercept = float(0.0)

            models.append({
                "segment": row.get(seg_col),
                "parameter": row.get(param_col),
                "driver": row.get(driver_col),
                "coefficient": coeff,
                "intercept": intercept
            })

        self._prepared_models = models
        print(f"Prepared {len(models)} model rows from mapping DataFrame.")

    def _get_applicable_model(self, segment: str, param: str, scenario_drivers: Set[str]) -> Optional[Dict[str, Any]]:

        for m in self._prepared_models:
            try:
                if (m["segment"] == segment and str(m["parameter"]).strip().upper() == str(param).strip().upper()
                        and m["driver"] in scenario_drivers):
                    return m
            except Exception:
                continue

        for m in self._prepared_models:
            try:
                if (str(m["segment"]).strip().lower() == "default" and str(m["parameter"]).strip().upper() == str(param).strip().upper()
                        and m["driver"] in scenario_drivers):
                    return m
            except Exception:
                continue

        return None

    def run_stress_test(self,
                        portfolio_df: pd.DataFrame,
                        scenario_df: pd.DataFrame,
                        mapping_df: pd.DataFrame) -> pd.DataFrame:

        if not isinstance(portfolio_df, pd.DataFrame):
            raise TypeError("portfolio_df must be a pandas.DataFrame")
        if not isinstance(scenario_df, pd.DataFrame):
            raise TypeError("scenario_df must be a pandas.DataFrame")
        if not isinstance(mapping_df, pd.DataFrame):
            raise TypeError("mapping_df must be a pandas.DataFrame")

        found_date_col = self._find_date_column(scenario_df)
        if found_date_col is None:
            raise ValueError("Could not find a date column in the scenario DataFrame. "
                             "Please include a 'Date' or similar column (e.g., 'Date', 'Period', 'Quarter').")
        self.date_col = found_date_col

        scenario_df = self._ensure_datetime_index(scenario_df, self.date_col)

        self._prepare_model_list(mapping_df)

        available_drivers = set(scenario_df.columns) - {self.date_col}

        pconf = self.portfolio_config
        required_portfolio_cols = pconf.get_required_columns()
        missing_portfolio_cols = [c for c in required_portfolio_cols if c not in portfolio_df.columns]
        if missing_portfolio_cols:
            raise ValueError(f"Portfolio DataFrame is missing columns: {missing_portfolio_cols}")

        results = []
        for _, scenario_step in scenario_df.iterrows():
            current_date = scenario_step[self.date_col]
            total_baseline_el = 0.0
            total_stressed_el = 0.0

            for _, asset in portfolio_df.iterrows():
                try:
                    segment = asset[pconf.segment_col]
                except Exception:
                    segment = asset.get(pconf.segment_col, None)

                try:
                    ead = float(asset[pconf.ead_col]) if pd.notna(asset[pconf.ead_col]) else 0.0
                except Exception:
                    ead = 0.0

                try:
                    baseline_pd = float(asset[pconf.pd_col]) if pd.notna(asset[pconf.pd_col]) else 0.0
                except Exception:
                    baseline_pd = 0.0

                try:
                    baseline_lgd = float(asset[pconf.lgd_col]) if pd.notna(asset[pconf.lgd_col]) else 0.0
                except Exception:
                    baseline_lgd = 0.0

                baseline_el = calculators.calculate_expected_loss(baseline_pd, baseline_lgd, ead)
                total_baseline_el += baseline_el

                pd_model = self._get_applicable_model(segment, "PD", available_drivers)
                lgd_model = self._get_applicable_model(segment, "LGD", available_drivers)

                stressed_pd = baseline_pd
                stressed_lgd = baseline_lgd

                if pd_model and pd_model.get("driver") in scenario_step.index:
                    try:
                        macro_value = scenario_step[pd_model["driver"]]
                        if pd.notna(macro_value) and macro_value != "":
                            stressed_pd = calculators.calculate_stressed_parameter(
                                float(macro_value),
                                float(pd_model.get("coefficient", 0.0)),
                                float(pd_model.get("intercept", 0.0))
                            )
                    except Exception:
                        stressed_pd = baseline_pd

                if lgd_model and lgd_model.get("driver") in scenario_step.index:
                    try:
                        macro_value = scenario_step[lgd_model["driver"]]
                        if pd.notna(macro_value) and macro_value != "":
                            stressed_lgd = calculators.calculate_stressed_parameter(
                                float(macro_value),
                                float(lgd_model.get("coefficient", 0.0)),
                                float(lgd_model.get("intercept", 0.0))
                            )
                    except Exception:
                        stressed_lgd = baseline_lgd

                try:
                    stressed_pd = float(stressed_pd)
                except Exception:
                    stressed_pd = baseline_pd
                try:
                    stressed_lgd = float(stressed_lgd)
                except Exception:
                    stressed_lgd = baseline_lgd

                stressed_el = calculators.calculate_expected_loss(stressed_pd, stressed_lgd, ead)
                total_stressed_el += stressed_el

            results.append({
                self.date_col: current_date,
                "Baseline_EL": total_baseline_el,
                "Stressed_EL": total_stressed_el
            })

        results_df = pd.DataFrame(results)

        if self.date_col in results_df.columns:
            results_df = results_df.set_index(self.date_col)

        print("Stress test simulation complete.")
        return results_df