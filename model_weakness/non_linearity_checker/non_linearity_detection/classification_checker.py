# ======================================================
# Classification Checker
# ======================================================
import numpy as np
import pandas as pd
import plotly.io as pio
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import pearsonr, spearmanr
from joblib import Parallel, delayed
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="X does not have valid feature names*", category=UserWarning)


class ClassificationChecker:
    def __init__(self, model, data, features, target_col,sub_technique, config):
        self.model = model
        self.data = data
        self.features = features
        self.target_col = target_col
        self.config = config
        self._setup_plotly_template()
        self.sub_technique = sub_technique

        self._output_mode = "all"
        self.correlation_analysis = self._wrap(self.correlation_analysis)
        self.logistic_regression_plots = self._wrap(self.logistic_regression_plots)
        self.logodds_plot = self._wrap(self.logodds_plot)

        # Master-level run commands
        self.table = self._master_runner("table")
        self.plot = self._master_runner("plot")
        self.__call__ = self._master_runner("all")   # so checker() works

        # -----------------------------------------------------------
        # Initialize active methods immediately
        # -----------------------------------------------------------
        all_methods = {
            "correlation_analysis": self.correlation_analysis,
            "logistic_regression_plots": self.logistic_regression_plots,
            "logodds_plot": self.logodds_plot
        }

        if self.sub_technique is None:
            self._active_methods = all_methods
        else:
            self._active_methods = {
                name: m for name, m in all_methods.items()
                if name in self.sub_technique
            }





    def _setup_plotly_template(self):
        pio.templates["m"] = pio.templates["plotly_white"]
        pio.templates["m"].layout.update(plot_bgcolor="white", font=dict(family="Arial", size=12))
        pio.templates["m"].data.table = [dict(header=dict(fill_color="lightgrey"))]
        pio.templates.default = "m"

    @staticmethod
    def modeva(df, feat="feature", imp="importance", eff=None, top=10):
        df = df.nlargest(top, imp).sort_values(imp, ascending=True)
        fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
                            specs=[[{"type":"bar"},{"type":"table"}]], horizontal_spacing=0.06)
        fig.add_trace(go.Bar(x=df[imp], y=df[feat], orientation='h', marker=dict(color='steelblue'), showlegend=False), 1, 1)
        cols = [df[feat], df[imp].round(3)]
        headers = [feat, imp]
        if eff:
            headers.append(eff)
            cols.append(df[eff])
        fig.add_trace(go.Table(header=dict(values=headers, fill_color='lightgrey'),
                               cells=dict(values=cols, fill_color='white')), 1, 2)
        fig.update_layout(title="Global explain", margin=dict(l=40,r=20,t=50,b=20))
        return fig
    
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



    def logistic_regression_plots(self):
        X = self.data[self.features]
        y = self.data[self.target_col]
        sample_size = min(1000, len(X))  # Sample for large datasets
        if sample_size < len(X):
            sample_idx = np.random.choice(len(X), sample_size, replace=False)
            X = X.iloc[sample_idx]
            y = y.iloc[sample_idx]

        for feature in self.features:
            X_feature = X[[feature]]
            fitted_model = self.model.__class__().fit(X_feature, y)
            x_vals = np.linspace(X_feature.min(), X_feature.max(), 100).reshape(-1, 1)
            y_pred = fitted_model.predict_proba(x_vals)[:, 1]

            if self._output_mode in ["all", "plot"]:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=X_feature[feature], y=y, mode='markers',
                                        name="Actual", opacity=0.6))
                fig.add_trace(go.Scatter(x=x_vals.flatten(), y=y_pred, mode='lines',
                                        name="Logistic Fit", line=dict(color="red")))
                fig.update_layout(title=f"Logistic Regression Fit: {feature}",
                                xaxis_title=feature, yaxis_title="P(y=1)")
                fig.update_layout(**self.eda_style())
                fig.show()



    def logodds_plot(self):
        sample_size = min(1000, len(self.data))  # Sample for large datasets
        if sample_size < len(self.data):
            sample_data = self.data.sample(sample_size, random_state=42)
        else:
            sample_data = self.data

        for feature in self.features:
            x = sample_data[feature].values
            y = sample_data[self.target_col].values
            n_bins = self.config.get('n_bins', 10)
            bins = pd.qcut(x, q=min(n_bins, len(x)), duplicates='drop')
            grouped = pd.DataFrame({'x': x, 'y': y, 'bin': bins}).groupby('bin').agg({'x': 'mean', 'y': 'mean'}).dropna()
            eps = 1e-6
            grouped['p_clip'] = grouped['y'].clip(eps, 1 - eps)
            grouped['logit'] = np.log(grouped['p_clip'] / (1 - grouped['p_clip']))

            if len(grouped) >= 2:
                slope, intercept = np.polyfit(grouped['x'].values, grouped['logit'].values, 1)
            else:
                slope, intercept = 0.0, grouped['logit'].mean() if len(grouped) > 0 else (0, 0)

            if self._output_mode in ["all", "plot"]:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=grouped['x'], y=grouped['logit'], mode='markers', name='Binned log-odds'))
                fig.add_trace(go.Scatter(x=grouped['x'],
                                        y=slope * grouped['x'] + intercept,
                                        mode='lines', name='Linear fit',
                                        line=dict(color='red')))
                fig.update_layout(title=f"Log-Odds vs {feature}",
                                xaxis_title=feature,
                                yaxis_title='log-odds')
                fig.update_layout(**self.eda_style())

                fig.show()



    def correlation_analysis(self):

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
                print("\nCorrelation Analysis with Linearity Classification:")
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
            print(f"Error in correlation analysis: {str(e)}")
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
                # DO NOT change parent._output_mode here
                # Let master runner control it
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
        print("\n=== Classification Checks ===")

        all_techniques = [
            ("correlation_analysis", self.correlation_analysis),
            ("logistic_regression_plots", self.logistic_regression_plots),
            ("logodds_plot", self.logodds_plot)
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


