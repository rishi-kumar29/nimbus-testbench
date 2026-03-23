# ======================================================
# Regression Checker
# ======================================================

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, spearmanr
from joblib import Parallel, delayed
import warnings
from statsmodels.gam.api import BSplines
import statsmodels.api as sm
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names*", category=UserWarning)

class RegressionChecker:
    def __init__(self, model, data, features, target_col,sub_technique, config):
        self.model = model
        self.data = data
        self.features = features
        self.target_col = target_col
        self.sub_technique = sub_technique
        self.config = config
        self._output_mode = "all"
        self.correlation_analysis_reg = self._wrap(self.correlation_analysis_reg)
        self.scatter_plots = self._wrap(self.scatter_plots)
        self.residual_plots = self._wrap(self.residual_plots)
        self.cr_plots = self._wrap(self.cr_plots)
        # Master-level run commands
        self.table = self._master_runner("table")
        self.plot = self._master_runner("plot")
        self.__call__ = self._master_runner("all")   # so checker() works

        # -----------------------------------------------------------
        # Initialize active methods here
        # -----------------------------------------------------------
        all_methods = {
            "correlation_analysis_reg": self.correlation_analysis_reg,
            "scatter_plots": self.scatter_plots,
            "residual_plots": self.residual_plots,
            "cr_plots": self.cr_plots
        }

        if self.sub_technique is None:
            self._active_methods = all_methods
        else:
            self._active_methods = {
                name: m for name, m in all_methods.items()
                if name in self.sub_technique
            }


    @staticmethod
    def eda_style():
        return dict(
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=60, r=40, t=60, b=60),
            font=dict(family="Arial, sans-serif", size=12, color="black"),
            xaxis=dict(
                showgrid=True,
                gridcolor="lightgray",
                zeroline=False,
                showline=True,
                linecolor="gray",
                mirror=True
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="lightgray",
                zeroline=False,
                showline=True,
                linecolor="gray",
                mirror=True
            ),
            legend=dict(
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="gray",
                borderwidth=1
            ),
            shapes=[dict(
                type="rect",
                xref="paper", yref="paper",
                x0=0, y0=0, x1=1, y1=1,
                line=dict(color="gray", width=2)
            )]
        )

    def scatter_plots(self):
        sample_size = min(1000, len(self.data))
        if sample_size < len(self.data):
            sample_data = self.data.sample(sample_size, random_state=42)
        else:
            sample_data = self.data

        for feature in self.features:
            if self._output_mode in ["all", "plot"]:
                fig = px.scatter(sample_data, x=feature, y=self.target_col, opacity=0.6)
                slope, intercept = np.polyfit(sample_data[feature], sample_data[self.target_col], 1)
                fig.add_trace(go.Scatter(x=sample_data[feature],
                                        y=slope * sample_data[feature] + intercept,
                                        mode="lines", name="Linear Fit", line=dict(color="red")))
                fig.update_layout(title=f"Scatter Plot: {feature} vs {self.target_col}",
                                xaxis_title=feature, yaxis_title=self.target_col)
                fig.update_layout(**self.eda_style())
                fig.show()

    def residual_plots(self):
        X = self.data[self.features]
        y = self.data[self.target_col]
        sample_size = min(1000, len(X))
        if sample_size < len(X):
            sample_idx = np.random.choice(len(X), sample_size, replace=False)
            X = X.iloc[sample_idx]
            y = y.iloc[sample_idx]

        fitted_model = self.model.__class__().fit(X, y)
        predictions = fitted_model.predict(X)
        residuals = y - predictions

        # fig = go.Figure()
        # fig.add_trace(go.Scatter(x=predictions, y=residuals, mode='markers',
        #                          marker=dict(size=6, opacity=0.6)))
        # fig.add_hline(y=0, line_dash="dash", line_color="red")
        # fig.update_layout(title="Residual Plot (Regression)",
        #                   xaxis_title="Predicted", yaxis_title="Residuals")
        # fig.update_layout(**self.eda_style())
        # fig.show()

        if self._output_mode in ["all", "plot"]:
            fig = go.Figure()

            # Scatter points
            fig.add_trace(go.Scatter(
                x=predictions,
                y=residuals,
                mode='markers',
                marker=dict(size=6, opacity=0.6)
            ))

            # Horizontal middle line (always visible)
            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="red",
                layer="above"          # <--- ensures it is visible
            )

            # Title + axis labels
            fig.update_layout(
                title="Residual Plot (Regression)",
                xaxis_title="Predicted",
                yaxis_title="Residuals"
            )

            # Custom EDA style with emphasis on midline visibility
            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=60, r=40, t=60, b=60),
                font=dict(family="Arial, sans-serif", size=12, color="black"),

                xaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=False,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=True,         # <--- MUST be True for residual midline
                    zerolinecolor="red",   # <--- matches your hline
                    zerolinewidth=1.5,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),

                legend=dict(
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray",
                    borderwidth=1
                ),

                # Border rectangle
                shapes=[dict(
                    type="rect",
                    xref="paper", yref="paper",
                    x0=0, y0=0, x1=1, y1=1,
                    line=dict(color="gray", width=2)
                )]
            )

            fig.show()






    def cr_plots(self, terms=None, smooth_k=-1):
        if terms is None:
            terms = [f for f in self.features if self.data[f].dtype in ['float64', 'int64']]

        data_clean = self.data[self.features + [self.target_col]].dropna()
        sample_size = min(1000, len(data_clean))
        if sample_size < len(data_clean):
            data_clean = data_clean.sample(sample_size, random_state=42)

        X = data_clean[self.features]
        y = data_clean[self.target_col]
        fitted_model = self.model.fit(X, y)
        predictions = fitted_model.predict(X)
        residuals = y - predictions

        for term in terms:
            coef = fitted_model.coef_[self.features.index(term)] if hasattr(fitted_model, 'coef_') else 1
            component_plus_residual = residuals + coef * data_clean[term]

            if self._output_mode in ["all", "plot"]:
            
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=data_clean[term],
                    y=component_plus_residual,
                    mode='markers',
                    marker=dict(size=6, opacity=0.6, color='gray')
                ))

                slope, intercept = np.polyfit(data_clean[term], component_plus_residual, 1)
                x_range = np.array([data_clean[term].min(), data_clean[term].max()])
                y_fit = slope * x_range + intercept
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=y_fit,
                    mode='lines',
                    name='Linear Fit',
                    line=dict(dash='dash', color='black')
                ))

                x_sorted = np.sort(data_clean[term].values)
                if smooth_k != -1 and smooth_k >= 3:
                    k_valid = min(max(int(smooth_k), 1), 5)
                    y_sorted = component_plus_residual.iloc[np.argsort(data_clean[term])]
                    spline = UnivariateSpline(x_sorted, y_sorted, k=k_valid, s=None)
                    y_smooth = spline(x_sorted)
                else:
                    x_term = data_clean[[term]].values
                    bs = BSplines(x_term, df=6, degree=3)
                    x_with_linear = np.hstack([x_term, bs.transform(x_term)])
                    x_with_const = sm.add_constant(x_with_linear)
                    gam = sm.GLM(y, x_with_const).fit()
                    y_smooth = gam.predict(x_with_const)

                fig.add_trace(go.Scatter(
                    x=x_sorted,
                    y=y_smooth,
                    mode='lines',
                    name='Smoother',
                    line=dict(color='blue')
                ))

                fig.update_layout(
                    title=f"Component + Residual Plot: {term} (k={smooth_k})",
                    xaxis_title=term,
                    yaxis_title=f"Component + Residual ({self.target_col})"
                )
                fig.update_layout(**self.eda_style())
                fig.show()


    def correlation_analysis_reg(self):
       
        try:
            # --- Validate inputs ---
            if self.data is None or self.target_col not in self.data.columns:
                raise ValueError("Data or target column not found")
            if not hasattr(self, 'features') or not self.features:
                raise ValueError("No features specified for analysis")

            # --- Configuration ---
            alpha = self.config.get('alpha', 0.05)
            min_data_points = self.config.get('min_data_points', 5)
            corr_threshold = self.config.get('corr_threshold', 0.6)
            diff_threshold = self.config.get('diff_threshold', 0.3)
            near_zero_threshold = self.config.get('near_zero_threshold', 0.05)

            # --- Filter numeric features ---
            numeric_features = [
                col for col in self.features
                if pd.api.types.is_numeric_dtype(self.data[col]) and col != self.target_col
            ]
            if not numeric_features:
                raise ValueError("No numeric features available for correlation analysis")

            def compute_corr(feature):
                try:
                    valid_data = self.data[[feature, self.target_col]].dropna()
                    if len(valid_data) < min_data_points:
                        return {
                            'Feature': feature,
                            'Pearson Correlation': np.nan,
                            'Spearman Correlation': np.nan,
                            'Pearson p-value': np.nan,
                            'Spearman p-value': np.nan,
                            'Relationship': 'No relationship'
                        }

                    if not pd.api.types.is_numeric_dtype(valid_data[self.target_col]):
                        raise ValueError(f"Target column {self.target_col} is non-numeric")

                    pearson_corr, pearson_p = pearsonr(valid_data[feature], valid_data[self.target_col])
                    spearman_corr, spearman_p = spearmanr(valid_data[feature], valid_data[self.target_col])

                    pearson_sig = pearson_p < alpha
                    spearman_sig = spearman_p < alpha
                    corr_diff = abs(pearson_corr - spearman_corr)

                    # --- Determine relationship ---
                    if (not pearson_sig and not spearman_sig) or \
                    (abs(pearson_corr) < near_zero_threshold and abs(spearman_corr) < near_zero_threshold):
                        relationship = 'No relationship'
                    elif pearson_sig and spearman_sig and corr_diff <= diff_threshold and abs(pearson_corr) >= corr_threshold:
                        relationship = 'Linear'
                    elif spearman_sig and (abs(pearson_corr) < corr_threshold or corr_diff > diff_threshold):
                        relationship = 'Non-linear'
                    else:
                        relationship = 'No relationship'

                    return {
                        'Feature': feature,
                        'Pearson Correlation': round(pearson_corr, 4),
                        'Spearman Correlation': round(spearman_corr, 4),
                        'Pearson p-value': round(pearson_p, 4),
                        'Spearman p-value': round(spearman_p, 4),
                        'Relationship': relationship
                    }

                except Exception as e:
                    return {
                        'Feature': feature,
                        'Pearson Correlation': np.nan,
                        'Spearman Correlation': np.nan,
                        'Pearson p-value': np.nan,
                        'Spearman p-value': np.nan,
                        'Relationship': f'Error: {str(e)}'
                    }

            # --- Parallel or sequential processing ---
            if len(numeric_features) > 10 and len(self.data) > 1000:
                results = Parallel(n_jobs=-1)(delayed(compute_corr)(f) for f in numeric_features)
            else:
                results = [compute_corr(f) for f in numeric_features]

            result_df = pd.DataFrame(results)
            result_df['Max Correlation'] = result_df[['Pearson Correlation', 'Spearman Correlation']].abs().max(axis=1)
            result_df = result_df.sort_values(by='Max Correlation', ascending=False).drop(columns='Max Correlation')

            # --- Print results ---
            if self._output_mode in ["all", "table"]:
                print("\nCorrelation Analysis with Linearity Classification (Regression):")
                print("-" * 70)
                print(result_df.to_string(index=False))
                print("-" * 70)
                print(f"Significance threshold (alpha): {alpha}")
                print(f"Minimum correlation threshold: {corr_threshold}")
                print(f"Max Pearson–Spearman diff for linear: {diff_threshold}")
                print(f"Near-zero threshold: {near_zero_threshold}")
                print(f"Minimum data points required: {min_data_points}")

                return result_df

        except Exception as e:
            print(f"Error in regression correlation analysis: {str(e)}")
            return pd.DataFrame()
        

    def _wrap(self, func):
        class Wrapper:
            def __init__(self, parent, f):
                self.parent = parent
                self.f = f

            def table(self):
                self.parent._output_mode = "table"
                return self.f()

            def plot(self):
                self.parent._output_mode = "plot"
                return self.f()

            def __call__(self):
                # ❗Important: DO NOT override output mode here.
                # Let _master_runner decide table / plot / all.
                return self.f()

        return Wrapper(self, func)


    def _master_runner(self, mode):
        def run_all_selected():
            self._output_mode = mode
            for name, method in self._active_methods.items():
                method()   # wrapped method, so table/plot works
            self._output_mode = "all"
        return run_all_selected


    def run_all(self):
        print("\n=== Regression Checks ===")

        # define all methods
        all_techniques = [
            ("correlation_analysis_reg", self.correlation_analysis_reg),
            ("scatter_plots", self.scatter_plots),
            ("residual_plots", self.residual_plots),
            ("cr_plots", self.cr_plots)
        ]

        # store only selected techniques
        if self.sub_technique is None:
            self._active_methods = dict(all_techniques)
        else:
            self._active_methods = {
                name: method for name, method in all_techniques
                if name in self.sub_technique
            }

        # run selected methods normally
        for name, method in self._active_methods.items():
            print(f"Running {name}...")
            method()
