import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.base import clone
import plotly.graph_objects as go
import plotly.io as pio
import warnings
warnings.filterwarnings("ignore")

class ClassificationBacktest:
    class RankOrderEvaluation:
        def __init__(self, model, data: pd.DataFrame, target_col: str, features: list, config: dict):
            self.model = model
            self.data = data
            self.target_col = target_col
            self.features = features
            self.config = config or {}
            self.score_range = self.config.get('score_range', (300, 900))
            self.n_bins = self.config.get('score_bins', 10)
            self.base_score = self.config.get('base_score', 600)
            self.pdo = self.config.get('pdo', 20)

        def evaluate(self):
            # Split dev and mon data 70/30
            dev_data, mon_data = train_test_split(self.data, test_size=0.3, random_state=42)

            # Use specified features or all except target
            if self.features is None:
                feature_cols = [col for col in dev_data.columns if col != self.target_col]
            else:
                feature_cols = self.features

            # Fit model
            if not hasattr(self.model, 'predict_proba'):
                self.model.fit(dev_data[feature_cols], dev_data[self.target_col])

            dev_probs = self.model.predict_proba(dev_data[feature_cols])[:, 1]
            mon_probs = self.model.predict_proba(mon_data[feature_cols])[:, 1]

            factor = self.pdo / np.log(2)
            offset = self.base_score

            dev_probs = np.clip(dev_probs, 1e-6, 1 - 1e-6)
            mon_probs = np.clip(mon_probs, 1e-6, 1 - 1e-6)

            dev_scores = offset + factor * np.log(dev_probs / (1 - dev_probs))
            mon_scores = offset + factor * np.log(mon_probs / (1 - mon_probs))

            bins = np.linspace(self.score_range[0], self.score_range[1], self.n_bins + 1)
            dev_labels = pd.cut(dev_scores, bins=bins, include_lowest=True)
            mon_labels = pd.cut(mon_scores, bins=bins, include_lowest=True)

            dev_default_rates = dev_data.groupby(dev_labels)[self.target_col].mean()
            mon_default_rates = mon_data.groupby(mon_labels)[self.target_col].mean()

            results = pd.DataFrame({
                'Score Interval': [f"({int(interval.left)}, {int(interval.right)})" for interval in dev_default_rates.index],
                'Development Default Rate': dev_default_rates.values,
                'Monitoring Default Rate': mon_default_rates.values
            }).dropna()

            return results
        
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


        def plot(self, rank_order_results):
            # Simple professional template
            pio.templates.default = "plotly_white"

            intervals = rank_order_results['Score Interval']
            dev_rates = rank_order_results['Development Default Rate']
            mon_rates = rank_order_results['Monitoring Default Rate']

            # Line plot
            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                x=intervals, y=dev_rates, mode='lines+markers',
                name='Development', line=dict(color='blue', width=2),
                marker=dict(size=6)
            ))
            fig_line.add_trace(go.Scatter(
                x=intervals, y=mon_rates, mode='lines+markers',
                name='Monitoring', line=dict(color='red', width=2),
                marker=dict(size=6)
            ))
            fig_line.update_layout(
                title='Rank Order Analysis: Development vs Monitoring Default Rates',
                xaxis_title='Score Interval',
                yaxis_title='Default Rate',
                height=400,
                width=800
            )
            fig_line.update_layout(**self.eda_style())

            # Bar plot
            fig_bar = go.Figure()
            x = np.arange(len(intervals))
            fig_bar.add_bar(x=x - 0.2, y=dev_rates, name='Development', width=0.4)
            fig_bar.add_bar(x=x + 0.2, y=mon_rates, name='Monitoring', width=0.4)
            fig_bar.update_layout(
                title="Development vs Monitoring Default Rates",
                xaxis=dict(tickmode='array', tickvals=x, ticktext=intervals, title="Score Interval"),
                yaxis_title="Default Rate",
                barmode='group',
                height=400,
                width=800
            )
            fig_bar.update_layout(**self.eda_style())

            return {'rank_order_line': fig_line, 'rank_order_bar': fig_bar}


    class KFoldEvaluation:
        def __init__(self, model, data: pd.DataFrame, target_col: str, features: list, config: dict):
            self.model = model
            self.data = data
            self.target_col = target_col
            self.features = features
            self.config = config or {}
            self.k = self.config.get('k', 5)

        def evaluate(self):
            # Use specified features or all except target
            if self.features is None:
                X = self.data.drop(columns=[self.target_col])
            else:
                X = self.data[self.features]
            y = self.data[self.target_col]

            kf = KFold(n_splits=self.k, shuffle=True, random_state=42)

            metrics = {
                'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'roc_auc': []
            }
            
            roc_data = {'fpr': [], 'tpr': [], 'auc': []}
            
            for train_index, test_index in kf.split(X):
                X_train, X_test = X.iloc[train_index], X.iloc[test_index]
                y_train, y_test = y.iloc[train_index], y.iloc[test_index]
                
                fold_model = clone(self.model)
                fold_model.fit(X_train, y_train)
                
                y_pred = fold_model.predict(X_test)
                y_proba = fold_model.predict_proba(X_test)[:, 1]
                
                metrics['accuracy'].append(accuracy_score(y_test, y_pred))
                metrics['precision'].append(precision_score(y_test, y_pred))
                metrics['recall'].append(recall_score(y_test, y_pred))
                metrics['f1'].append(f1_score(y_test, y_pred))
                metrics['roc_auc'].append(roc_auc_score(y_test, y_proba))
                
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                roc_data['fpr'].append(fpr)
                roc_data['tpr'].append(tpr)
                roc_data['auc'].append(roc_auc_score(y_test, y_proba))
            
            metrics_summary = {}
            for metric_name, values in metrics.items():
                metrics_summary[metric_name] = {
                    'min': min(values), 'mean': np.mean(values), 'max': max(values)
                }

            return {'metrics': pd.DataFrame(metrics_summary), 'roc_data': roc_data}
        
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

        def plot(self, kfold_results):
            # Simple professional template
            pio.templates.default = "plotly_white"

            fig = go.Figure()

            for i, (fpr, tpr, auc) in enumerate(zip(kfold_results['roc_data']['fpr'],
                                                    kfold_results['roc_data']['tpr'],
                                                    kfold_results['roc_data']['auc'])):
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode='lines', 
                    name=f'Fold {i + 1} (AUC={auc:.2f})'
                ))

            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode='lines',
                line=dict(dash='dash', color='black'), 
                showlegend=False
            ))

            fig.update_layout(
                title='ROC Curves - K-Fold Cross Validation',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=400,
                width=800
            )
            fig.update_layout(**self.eda_style())

            return fig

    def __init__(self, model, data: pd.DataFrame, target_col: str, sub_technique: str = 'rank_order', features: list = None, config: dict = None):
        self.model = model
        self.data = data
        self.target_col = target_col
        self.features = features
        self.sub_technique = sub_technique.lower()
        self.config = config or {}
        self._results = None

        if self.sub_technique == 'rank_order':
            self.evaluator = self.RankOrderEvaluation(model, data, target_col, features, self.config)
        elif self.sub_technique == 'kfold':
            self.evaluator = self.KFoldEvaluation(model, data, target_col, features, self.config)
        else:
            raise ValueError(f"Unknown sub_technique for ClassificationBacktest: {sub_technique}")

    def table(self):
        """Get results as DataFrame only - no display"""
        if self._results is None:
            self._results = self.evaluator.evaluate()
        
        if self.sub_technique == 'rank_order':
            return self._results
        elif self.sub_technique == 'kfold':
            return self._results['metrics']

    def plot(self):
        """Display plots only"""
        if self._results is None:
            self._results = self.evaluator.evaluate()
        plots = self.evaluator.plot(self._results)
        if isinstance(plots, dict):
            for fig in plots.values():
                fig.show()
        else:
            plots.show()

    def show(self):
        """Display formatted results only - no DataFrame return"""
        results = self.table()
        
        print("\n" + "="*60)
        print(f"BACKTESTING RESULTS - CLASSIFICATION MODEL")
        print("="*60)
        print(f"Target: {self.target_col} | Features: {len(self.features) if self.features else 'All'} | Technique: {self.sub_technique}")
        print()
        
        print(results.to_string(index=False))
        print("="*60)
