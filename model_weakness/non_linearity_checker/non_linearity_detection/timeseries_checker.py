# ======================================================
# Time Series Checker
# ======================================================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names*", category=UserWarning)

class TimeSeriesChecker:
    def __init__(self, model, data, features, target_col, sub_technique,config):
        self.model = model
        #self.data = self._validate_data(data, target_col, features)
        self.data = data
        self.target_col = target_col
        self.features = features
        self.config = self._set_config(config)
        #self.config = config
        self.residuals = self._extract_residuals()
        self.sub_technique = sub_technique
        self._output_mode = "all"
        self.bds_test = self._wrap(self.bds_test)
        self.scatter_with_linear_fit = self._wrap(self.scatter_with_linear_fit)
        self.residual_plot = self._wrap(self.residual_plot)

        # Master-level run commands
        self.table = self._master_runner("table")
        self.plot = self._master_runner("plot")
        self.__call__ = self._master_runner("all")   # so checker() works

        # -----------------------------------------------------------
        # Initialize active methods immediately
        # -----------------------------------------------------------
        all_methods = {
            "bds_test": self.bds_test,
            "scatter_with_linear_fit": self.scatter_with_linear_fit,
            "residual_plot": self.residual_plot,
        }

        if self.sub_technique is None:
            self._active_methods = all_methods
        else:
            self._active_methods = {
                name: m for name, m in all_methods.items()
                if name in self.sub_technique
            }
    





    def _set_config(self, config):
        default = {
            'lag_plot': True,
            'acf_plot': True,
            'pacf_plot': True,
            'residual_plot': True,
            'bds_test': True,
            'acf_data_source': 'target',
            'pacf_data_source': 'residuals',
            'lags': 1,
            'nlags': 20,
            'embedding_dim': 2,
            'epsilon': 0.5,
            'distance_multiplier': 1.5
        }
        return {**default, **(config or {})}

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
    
    def _extract_residuals(self):
        if not hasattr(self.model, "resid"):
            raise ValueError("Model must have a 'resid' attribute.")
        residuals = self.model.resid
        if isinstance(residuals, pd.Series):
            residuals = residuals.values
        if len(residuals) < 10:
            raise ValueError("Residuals too short for analysis.")
        return residuals

    def scatter_with_linear_fit(self):

        sample_size = min(1000, len(self.data))
        if sample_size < len(self.data):
             sample_data = self.data.sample(sample_size, random_state=42)
        else:
             sample_data = self.data


        target = sample_data[self.target_col]

        for feature_name in self.features:
            if feature_name not in sample_data.columns:
                print(f"Warning: Feature '{feature_name}' not found in data. Skipping...")
                continue

            feature = sample_data[feature_name]
            
            # Align target and feature to ensure matching indices
            # Convert PeriodIndex to regular index if needed to avoid alignment issues
            aligned_data = pd.DataFrame({
                'target': target.values,
                'feature': feature.values
            })
            target_aligned = aligned_data['target']
            feature_aligned = aligned_data['feature']

             # Add constant term for linear regression
            X = sm.add_constant(feature_aligned)
            model = sm.OLS(target_aligned, X).fit()
            fitted_values = model.fittedvalues

            if self._output_mode in ["all", "plot"]:
                # Create scatter plot with linear fit
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=feature_aligned,
                    y=target_aligned,
                    mode='markers',
                    name='Data Points',
                    marker=dict(size=6, opacity=0.6)
                ))
                fig.add_trace(go.Scatter(
                    x=feature_aligned,
                    y=fitted_values,
                    mode='lines',
                    name='Linear Fit',
                    line=dict(color='red', width=2)
                ))
                fig.update_layout(
                    title=f"Scatter Plot of {self.target_col} vs {feature_name} with Linear Fit",
                    xaxis_title=feature_name,
                    yaxis_title=self.target_col
                )
                fig.update_layout(**self.eda_style())
                fig.show()


    def residual_plot(self):

        if not self.config['residual_plot']:
            return

        for feature_name in self.features:
            print(f"\n--- Residual Plot for Feature: {feature_name} ---")

            sample_size = min(1000, len(self.residuals))
            if sample_size < len(self.residuals):
                sample_idx = np.random.choice(len(self.residuals), sample_size, replace=False)
                x = sample_idx
                y = self.residuals[sample_idx]
            else:
            #    x = np.arange(len(self.residuals))
            #    y = self.residuals
                # Use datetime feature if available for x-axis
                if feature_name in self.data.columns and np.issubdtype(self.data[feature_name].dtype, np.datetime64):
                    x = self.data[feature_name]
                else:
                    x = np.arange(len(self.residuals))
                y = self.residuals

            if self._output_mode in ["all", "plot"]:
                fig = go.Figure()

                # Scatter points
                fig.add_trace(go.Scatter(
                    x=x,
                    y=y,
                    mode='markers',
                    marker=dict(size=6, opacity=0.6)
                ))

                # Horizontal midline
                fig.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color="red",
                    layer="above"
                )

                # Titles
                fig.update_layout(
                    title=f'Residuals of {self.target_col} vs Observation Index ({feature_name})',
                    xaxis_title='Observation Index',
                    yaxis_title=f'Residuals ({self.target_col})'
                )

                # ---- Finalized Custom EDA Style ----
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
                        mirror=False     # <--- Important fix for clean border
                    ),

                    yaxis=dict(
                        showgrid=True,
                        gridcolor="lightgray",
                        zeroline=True,          # show horizontal midline
                        zerolinecolor="red",
                        zerolinewidth=1.5,
                        showline=True,
                        linecolor="gray",
                        mirror=False            # <--- Important fix for clean border
                    ),

                    legend=dict(
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="gray",
                        borderwidth=1
                    ),

                    # Outer border
                    shapes=[dict(
                        type="rect",
                        xref="paper", yref="paper",
                        x0=0, y0=0, x1=1, y1=1,
                        line=dict(color="gray", width=2)
                    )]
                )

                fig.show()



    def _compute_correlation_integral(self, data, m, epsilon):
        n = len(data)
        if n < m + 1:
            raise ValueError(f"Data length ({n}) is too short for embedding dimension {m}.")

        # Adjust sample size to ensure enough data for embedding
        sample_size = min(1000, n)
        if sample_size < m + 1:
            sample_size = n  # Use all data if sampling would be too small
        if sample_size < n:
            sample_idx = np.random.choice(n, sample_size, replace=False)
            data = data[sample_idx]

        # Create embedded vectors with consistent shape
        n = len(data)
        embedded = np.zeros((n - m + 1, m))
        for i in range(m):
            embedded[:, i] = data[i:n - m + 1 + i]

        if embedded.shape[0] < 2:
            raise ValueError("Not enough data points after embedding.")

        # Vectorized distance computation
        count = 0
        total_pairs = 0
        for i in range(len(embedded)):
            distances = np.max(np.abs(embedded[i] - embedded[i+1:]), axis=1)
            count += np.sum(distances < epsilon)
            total_pairs += len(distances)

        return count / total_pairs if total_pairs > 0 else 0

    def bds_test(self, embedding_dim=2, epsilon=0.5):
        """Run BDS test for each feature using same residual logic."""
        if not self.config.get('bds_test', True):
            print("\nBDS test skipped: Disabled in configuration.")
            return

        for feature_name in self.features:
            print(f"\n--- Performing BDS Statistical Test for Feature: {feature_name} ---")
            try:
                std_residuals = (self.residuals - np.mean(self.residuals)) / np.std(self.residuals)
                if len(std_residuals) < embedding_dim + 1:
                    raise ValueError(f"Residuals array too short for embedding dimension {embedding_dim}.")

                epsilon_scaled = epsilon * np.std(std_residuals)
                Cm = self._compute_correlation_integral(std_residuals, embedding_dim, epsilon_scaled)
                C1 = self._compute_correlation_integral(std_residuals, 1, epsilon_scaled)
                n = len(std_residuals) - embedding_dim + 1
                bds_stat = np.sqrt(n) * (Cm - C1 ** embedding_dim)
                sigma = np.sqrt(4 * C1**2 * (1 - C1**2))

                if sigma == 0:
                    raise ValueError("Standard deviation is zero, cannot compute BDS statistic.")

                bds_stat = bds_stat / sigma
                p_value = 2 * (1 - norm.cdf(np.abs(bds_stat)))

                if self._output_mode in ["all", "table"]:


                    print(f"BDS Test Statistic: {bds_stat:.4f}")
                    print(f"BDS P-Value: {p_value:.4f}")
                    if p_value < 0.05:
                        print("Result: The BDS test suggests nonlinear structure in residuals.")
                    else:
                        print("Result: The BDS test suggests linear residual structure.")
            except Exception as e:
                    print(f"BDS test failed for '{feature_name}' with error: {e}")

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
                # ❗ Do NOT reset output mode here.
                # Let _master_runner control it.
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
        print("\n=== Time-Series Checks ===")

        all_techniques = [
            ("bds_test", self.bds_test),
            ("scatter_with_linear_fit", self.scatter_with_linear_fit),
            ("residual_plot", self.residual_plot),
        ]

        # store selected
        if self.sub_technique is None:
            self._active_methods = dict(all_techniques)
        else:
            self._active_methods = {
                name: method for name, method in all_techniques
                if name in self.sub_technique
            }

        # run them
        for name, method in self._active_methods.items():
            print(f"Running {name}...")
            method()
