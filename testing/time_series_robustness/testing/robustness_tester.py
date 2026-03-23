import pandas as pd
import numpy as np
from typing import List, Dict, Union
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import display

from ..utils.metrics import compute_metrics

class TimeSeriesRobustnessTester:
    MIN_FOLD_SIZE = 25
    def __init__(self, model, X: pd.DataFrame, y: pd.Series):
        """
        Initialize the robustness tester with a model and time series data
        
        Args:
            model: The time series model to test
            X: Features DataFrame
            y: Target Series
        """
        self._validate_inputs(X, y)
        self.X = X.copy()
        self.y = y.copy()
        self.model = model
        self.fitted_model = self._safe_fit_model(model, X, y)
        self.results = []
        self.difference_table = pd.DataFrame()

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Validate input data requirements"""
        if not isinstance(X.index, (pd.DatetimeIndex, pd.PeriodIndex)):
            raise ValueError("X must have datetime index")
        if not isinstance(y.index, (pd.DatetimeIndex, pd.PeriodIndex)):
            raise ValueError("y must have datetime index")
        if len(X) != len(y):
            raise ValueError("X and y must have same length")
        if not X.index.equals(y.index):
            raise ValueError("X and y indices must match")

    def _safe_fit_model(self, model, X: pd.DataFrame, y: pd.Series):
        """Safely fit model with error handling"""
        try:
            fitted = clone(model).fit(X, y)
            # Check if model wrapper indicates it failed to fit
            if hasattr(fitted, '_fitted') and not fitted._fitted:
                if hasattr(fitted, '_last_error') and fitted._last_error:
                    print(f"Model fitting failed: {fitted._last_error}")
                else:
                    print(f"Model fitting failed: Unknown error")
                return None
            return fitted
        except Exception as e:
            print(f"Model fitting failed: {str(e)}")
            return None

    def _compute_metrics(self, y_true: pd.Series, y_pred: np.ndarray, 
                     metrics: List[str] = None) -> Dict[str, float]:
        """Compute evaluation metrics using the utils function"""
        return compute_metrics(y_true, y_pred, n_features=self.X.shape[1], metrics=metrics)

    def evaluate_model(self, model, X_train, y_train, X_test, y_test, metrics=None):
        """
        Fit the model, generate predictions, and evaluate with metrics.
        """
        # Fit model
        model.fit(X_train, y_train)
    
        # Predict
        y_pred = model.predict(X_test)
    
        # Compute metrics using the helper
        results = self._compute_metrics(y_test, y_pred, metrics=metrics)
    
        return results, y_pred

    def temporal_cross_validation(self, n_splits: int = 5, 
                              metrics: List[str] = None) -> pd.DataFrame:
        """Perform temporal cross-validation with statistical columns"""
        if metrics is None:
            metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
            
        if self.fitted_model is None:
            print("No fitted model available")
            return pd.DataFrame()
        
        # Check if first fold has at least 25 samples
        tscv_check = TimeSeriesSplit(n_splits=n_splits)
        first_train_idx, _ = next(tscv_check.split(self.X))
        if len(first_train_idx) < 25:
            print(f"⚠️ Temporal CV skipped: first training fold has only {len(first_train_idx)} samples (minimum required = 25)")
            return pd.DataFrame()
            
        y_pred_full = self.fitted_model.predict(self.X)
        full_scores = self._compute_metrics(self.y, y_pred_full, metrics)
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_rows = []
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(self.X), start=1):
            if len(train_idx) < self.MIN_FOLD_SIZE:
                print(
                    f"⚠️  Temporal CV Fold {fold} skipped: "
                    f"only {len(train_idx)} samples available "
                    f"(minimum required = {self.MIN_FOLD_SIZE})"
                )
                continue
                
            try:
                X_train, X_test = self.X.iloc[train_idx], self.X.iloc[test_idx]
                y_train, y_test = self.y.iloc[train_idx], self.y.iloc[test_idx]

                model_clone = clone(self.model)

                if hasattr(model_clone, "uses_exogenous") and not model_clone.uses_exogenous:
                    model_clone.fit(None, y_train)
                    y_pred = model_clone.predict(X_test)  # X only used for length/index
                else:
                    model_clone.fit(X_train, y_train)
                    y_pred = model_clone.predict(X_test)

                fold_scores = self._compute_metrics(y_test, y_pred, metrics)

                result = {
                    'Test Type': 'Temporal CV',
                    'Feature': f'Fold {fold}',
                    'count_train': len(train_idx),
                    'count_test': len(test_idx),
                    **fold_scores,
                }
                
                self.results.append(result)
                cv_rows.append(result)

            except Exception as e:
                print(f"Temporal CV fold {fold} failed: {str(e)}")
                continue

        return pd.DataFrame(cv_rows) if cv_rows else pd.DataFrame()


    def missing_data_test(self, missing_fracs: List[float] = None,
                         metrics: List[str] = None) -> pd.DataFrame:
        """Test model robustness to missing data with statistical columns"""
        if missing_fracs is None:
            missing_fracs = [0.1, 0.3, 0.5]
        if metrics is None:
            metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
            
        if self.fitted_model is None:
            print("No fitted model available")
            return pd.DataFrame()
    
        y_pred_full = self.fitted_model.predict(self.X)
        base_scores = self._compute_metrics(self.y, y_pred_full, metrics)
    
        rows = []
        for frac in missing_fracs:
            try:
                n_missing = max(1, int(len(self.X) * frac))
                missing_idx = np.random.choice(len(self.X), size=n_missing, replace=False)
    
                X_missing = self.X.copy()
                for col in X_missing.columns:
                    X_missing.iloc[missing_idx, X_missing.columns.get_loc(col)] = np.nan
    
                X_imp = X_missing.ffill().bfill()
                y_pred_imp = self.fitted_model.predict(X_imp)
                pert_scores = self._compute_metrics(self.y, y_pred_imp, metrics)
    
                # Calculate statistics
                # stat_values = {
                #     'min_value': np.min([pert_scores[m] for m in metrics]),
                #     'max_value': np.max([pert_scores[m] for m in metrics]),
                #     'std_dev': np.std([pert_scores[m] for m in metrics]),
                #     'range': np.ptp([pert_scores[m] for m in metrics])
                # }
    
                result = {
                    'Test Type': 'Missing Data',
                    'Feature': f'{int(frac * 100)}% Missing',
                    'missing_fraction': frac,
                    **pert_scores,
                    # **stat_values
                }
                
                self.results.append(result)
                rows.append(result)
    
            except Exception as e:
                print(f"Missing data test at {frac:.0%} failed: {str(e)}")
                continue
                
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def run_full_suite(self, temporal_cv_splits: int = 5,
                      missing_fracs: List[float] = None,
                      metrics: List[str] = None) -> None:
        """
        Runs all included robustness tests and collects results.
        """
        if missing_fracs is None:
            missing_fracs = [0.1, 0.3, 0.5]
        if metrics is None:
            metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
            
        self.temporal_cross_validation(n_splits=temporal_cv_splits, metrics=metrics)
        self.missing_data_test(missing_fracs=missing_fracs, metrics=metrics)

    def get_results_summary(self) -> pd.DataFrame:
        """Get consolidated results with statistical columns"""
        if not self.results:
            return pd.DataFrame()
            
        df = pd.DataFrame(self.results)
        
        # Ensure numeric types
        numeric_cols = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
                    #    'min_value', 'max_value', 'std_dev', 'range']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].round(2)  # Round to 2 decimals
        
        return df

    def plot_results(self, metrics: List[str] = None):
        """Plot the robustness test results for specified metrics with custom titles."""
        df = self.get_results_summary()
        if df.empty:
            print("No results to plot")
            return
    
        # Clean data
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        model_name = str(self.model.__class__.__name__)
    
        # Map wrapper name to friendly title
        title_map = {
            'OLSTimeSeriesWrapper': 'OLS Robustness Testing',
            'ARIMAWrapper': 'ARIMA Robustness Testing',
            'ARIMAXWrapper': 'ARIMAX Robustness Testing',
            'SARIMAWrapper': 'SARIMA Robustness Testing',
            'ExponentialSmoothingWrapper': 'ETS Robustness Testing',
            'LSTMWrapper': 'LSTM Robustness Testing',
            'ProphetWrapper': 'Prophet Robustness Testing'
        }
        display_title = title_map.get(model_name, f"{model_name} Robustness Testing")
    
        df['Model'] = model_name
        if metrics is None:
            metrics = [col for col in df.columns if col in ['mae', 'rmse', 'r2', 'mape', 'adj_r2', 'mse']]
        else:
            metrics = [m.lower() for m in metrics if m.lower() in df.columns]
    
        if not metrics:
            print("No valid metrics to plot")
            return
    
        # Reshape for plotting
        plot_df = pd.melt(
            df,
            id_vars=['Test Type', 'Feature', 'Model'],
            value_vars=metrics,
            var_name='Metric',
            value_name='Value'
        ).dropna()
    
        # Create individual plots for each metric to ensure proper spacing
        fig = make_subplots(
            rows=len(metrics),
            cols=1,
            subplot_titles=[m.upper() for m in metrics],
            vertical_spacing=0.1
        )
    
        # Get unique test types for consistent coloring
        test_types = plot_df['Test Type'].unique()
        colors = px.colors.qualitative.Plotly
    
        for i, metric in enumerate(metrics, 1):
            metric_df = plot_df[plot_df['Metric'] == metric]
            
            for j, test_type in enumerate(test_types):
                type_df = metric_df[metric_df['Test Type'] == test_type]
                fig.add_trace(
                    go.Bar(
                        x=type_df['Feature'],
                        y=type_df['Value'],
                        name=test_type,
                        marker_color=colors[j % len(colors)],
                        legendgroup=test_type,
                        showlegend=True if i == 1 else False
                    ),
                    row=i,
                    col=1
                )
    
        # Update layout
        fig.update_layout(
            title_text=display_title,
            height=400 * len(metrics),
            width=900,
            margin=dict(l=50, r=50, t=100, b=100),
            hovermode="closest",
            legend_title="Test Type"
        )
    
        # Update y-axis titles
        for i, metric in enumerate(metrics, 1):
            fig.update_yaxes(title_text=metric.upper(), row=i, col=1)
    
        fig.show()
        
    @staticmethod
    def run_models_and_compare(models: dict,
                             X: pd.DataFrame,
                             y: pd.Series,
                             temporal_cv_splits: int = 5,
                             missing_fracs: List[float] = None,
                             metrics: List[str] = None,
                             results_csv: str = None,
                             summary_csv: str = None,
                             plot: bool = False,
                             plot_metric: Union[str, List[str]] = None,
                             return_testers: bool = False):
        """Run all tests and show both tables and plots for each model"""
        if missing_fracs is None:
            missing_fracs = [0.1, 0.3, 0.5]
        if metrics is None:
            metrics = ['mae', 'rmse', 'r2']
        
        # Ensure plot_metric is in metrics
        if plot_metric:
            if isinstance(plot_metric, list):
                # If plot_metric is a list, extend metrics with it
                for pm in plot_metric:
                    if pm not in metrics:
                        metrics.append(pm)
            else:
                # If plot_metric is a string, append it
                if plot_metric not in metrics:
                    metrics.append(plot_metric)
                
        all_results = []
        testers = {}
        
        for name, model in models.items():
            print(f"\n{'='*60}\nTesting model: {name}\n{'='*60}")
            tester = TimeSeriesRobustnessTester(model, X, y)
            
            # Check if model fitted successfully
            if tester.fitted_model is None:
                print(f"⚠️  Warning: {name} failed to fit. Skipping tests for this model.")
                if hasattr(model, '_last_error') and model._last_error:
                    print(f"   Error: {model._last_error}")
                continue
            
            tester.run_full_suite(temporal_cv_splits, missing_fracs, metrics)
            testers[name] = tester
            
            # Get and display results for this model
            model_results = tester.get_results_summary()
            
            # Only add results if we have valid data
            if not model_results.empty:
                # Check if we have at least one valid (non-NaN) metric value
                metric_cols = [col for col in model_results.columns 
                              if col in ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']]
                has_valid_data = False
                for col in metric_cols:
                    if col in model_results.columns:
                        valid_values = pd.to_numeric(model_results[col], errors='coerce').dropna()
                        if len(valid_values) > 0:
                            has_valid_data = True
                            break
                
                if has_valid_data:
                    model_results['Model'] = name
                    all_results.append(model_results)
                    
                    if plot:
                        # Display table
                        print(f"\nResults for {name}:")
                        display(model_results)
                        
                        # Show plots for this model
                        tester.plot_results(metrics)

                    for test_type in model_results["Test Type"].unique():
                        table = TimeSeriesRobustnessTester.build_kfold_summary_table(
                            results_df=model_results,
                            metrics=metrics,
                            model_name=name,
                            test_type=test_type
                        )

                        print(f"\n{table.attrs['title']}")
                        display(table)
                else:
                    print(f"⚠️  Warning: {name} produced no valid results. Skipping from comparison.")
            else:
                print(f"⚠️  Warning: {name} produced no results. Skipping from comparison.")
        
        # Combine all results
        final_results = pd.concat(all_results, ignore_index=True)
        if results_csv:
            final_results.to_csv(results_csv, index=False)
        
        # Generate comparison data
        # avg_results = TimeSeriesRobustnessTester.compare_all_models(final_results)
        # if summary_csv:
        #     avg_results.to_csv(summary_csv, index=False)
        
        # if plot and plot_metric:
        #     # Show final comparison plot
        #     print("\nFinal Model Comparison:")
        #     if isinstance(plot_metric, list):
        #         # If plot_metric is a list, plot each metric
        #         for pm in plot_metric:
        #             TimeSeriesRobustnessTester.plot_metric_comparison(avg_results, pm)
        #     else:
        #         # If plot_metric is a string, plot it
        #         TimeSeriesRobustnessTester.plot_metric_comparison(avg_results, plot_metric)
        
        return (final_results, testers) if return_testers else (final_results)

    @staticmethod
    def compare_all_models(final_results: pd.DataFrame):
        """Compare models and prepare data for plotting with Plotly"""
        # Get all available metrics from results
        available_metrics = [col for col in final_results.columns 
                            if col in ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']]
        
        comparison_data = []
        for metric in available_metrics:
            for model in final_results['Model'].unique():
                values = final_results[(final_results['Model'] == model)][metric]
                # Filter out NaN values and only include if we have valid data
                valid_values = pd.to_numeric(values, errors='coerce').dropna()
                if len(valid_values) > 0:
                    comparison_data.append({
                        'Model': model,
                        'Metric': metric,
                        'Mean': round(valid_values.mean(), 3),  
                        'Std': round(valid_values.std(), 3) if len(valid_values) > 1 else 0.000  
                    })
                
        avg_results = pd.DataFrame(comparison_data)

        return pd.DataFrame(comparison_data)

    @staticmethod
    def plot_model_comparison(avg_results: pd.DataFrame, metric: str):
        """Plot comparison for any supported metric."""
        metric = metric.lower()  # Normalize case
        supported_metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
        
        if metric not in supported_metrics:
            print(f"Error: {metric} is not a supported metric. Choose from: {', '.join(supported_metrics)}")
            return
        
        metric_data = avg_results[avg_results['Metric'] == metric].copy()
        metric_data['Score'] = pd.to_numeric(metric_data['Score'], errors='coerce')
        metric_data.dropna(subset=['Score'], inplace=True)
        
        if metric_data.empty:
            print(f"No valid data for {metric}")
            return
        
        # Determine if higher is better
        higher_better = metric in ['r2', 'adj_r2']
        metric_data = metric_data.sort_values('Score', ascending=not higher_better)
        
        fig = px.bar(
            metric_data,
            x='Model',
            y='Score',
            color='Model',
            text='Score',
            title=f'Model Comparison - {metric.upper()}',
            labels={'Score': metric.upper()},
            text_auto='.3f'
        )
        
        fig.update_layout(
            showlegend=False,
            xaxis_title="Models",
            yaxis_title=metric.upper(),
            xaxis={'categoryorder': 'array', 'categoryarray': metric_data['Model'].tolist()},
            margin=dict(l=50, r=50, t=80, b=50)  # Add margins to prevent cutoff
        )
        
        fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig.show()

    @staticmethod
    def plot_metric_comparison(avg_results: pd.DataFrame, metric: str):
        """
        Simplified Plotly bar plot for model comparison of a specific metric.
        Each model has a distinct color and a baseline line shows the mean.
        """
        metric = metric.lower()
        supported_metrics = ['mae', 'rmse', 'r2', 'mse', 'mape', 'adj_r2']
        if metric not in supported_metrics:
            print(f"Error: '{metric}' not supported. Choose from: {', '.join(supported_metrics)}")
            return
    
        # Filter data for the selected metric
        metric_data = avg_results[avg_results['Metric'] == metric].copy()
        if metric_data.empty:
            print(f"No data available for metric: {metric}")
            return
        
        # Filter out NaN values
        metric_data['Mean'] = pd.to_numeric(metric_data['Mean'], errors='coerce')
        metric_data = metric_data.dropna(subset=['Mean'])
        
        if metric_data.empty:
            print(f"No valid data for metric: {metric}")
            return
    
        # Sort models by performance
        higher_better = metric in ['r2', 'adj_r2']
        metric_data = metric_data.sort_values('Mean', ascending=not higher_better)
    
        # Compute baseline (mean across all models)
        baseline = metric_data['Mean'].mean()
    
        # Round numbers to 2 decimals for display
        metric_data['Mean'] = metric_data['Mean'].round(2)
    
        # Create Plotly bar chart with distinct colors for each model
        fig = go.Figure()
    
        colors = px.colors.qualitative.Plotly  # color palette
        for i, row in metric_data.iterrows():
            fig.add_trace(go.Bar(
                x=[row['Model']],
                y=[row['Mean']],
                text=[row['Mean']],
                textposition='outside',
                marker_color=colors[i % len(colors)],
                name=row['Model']
            ))
    
        # Add baseline line
        fig.add_trace(go.Scatter(
            x=metric_data['Model'],
            y=[baseline]*len(metric_data),
            mode='lines+markers',
            line=dict(color='red', dash='dash'),
            name=f'Baseline ({baseline:.2f})',
            text=[f"{baseline:.2f}"]*len(metric_data),
            textposition='bottom right'
        ))
    
        fig.update_layout(
            title=f"Model Comparison - {metric.upper()}",
            xaxis_title="Models",
            yaxis_title=metric.upper(),
            height=500,
            width=900,
            margin=dict(t=80, b=80, l=80, r=80),  # Increased margins
            showlegend=True,
            plot_bgcolor='white',
            hovermode="x unified"
        )
    
        fig.show()

    @staticmethod
    def build_kfold_summary_table(
        results_df: pd.DataFrame,
        metrics: list,
        model_name: str,
        test_type: str = None
    ) -> pd.DataFrame:
        """
        Build a K-Fold-style summary table:
        Rows = Minimum / Maximum / Mean
        Columns = Metrics
        """

        if test_type:
            results_df = results_df[results_df["Test Type"] == test_type]

        summary = {}

        for metric in metrics:
            if metric not in results_df.columns:
                continue

            values = pd.to_numeric(results_df[metric], errors="coerce").dropna()
            if values.empty:
                continue

            summary[metric.upper()] = {
                "Minimum": round(values.min(), 3),
                "Maximum": round(values.max(), 3),
                "Mean": round(values.mean(), 3),
            }

        summary_df = pd.DataFrame(summary)
        summary_df.index.name = "SCORE"

        title = f"{model_name}"
        if test_type:
            title += f" ({test_type})"

        summary_df.attrs["title"] = title

        return summary_df
