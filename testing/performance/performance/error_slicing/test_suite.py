import numpy as np
import pandas as pd
import xgboost as xgb
import warnings
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
)
#from sdk.performance.error_slicing.diagnose_result import DiagnoseResult
from diagnose_result import DiagnoseResult

class TestSuite:
    """Evaluate model performance and perform slicing diagnostics."""

    def __init__(self, dataset, model, task_type=None, positive_class=None):
        self.dataset = dataset
        self.model = model
        self.task_type = task_type or self._infer_task_type(dataset.train_y)
        self.positive_class = positive_class
        self._prepare_predictions()

    def _infer_task_type(self, y):
        if pd.api.types.is_numeric_dtype(y):
            if y.nunique() <= 20 and set(y.dropna().unique()).issubset({0, 1}):
                return "binary"
            elif y.nunique() <= 20:
                return "multiclass"
            else:
                return "regression"
        return "unknown"

    def _predict(self, X):
        if hasattr(self.model, 'predict_proba'):
            preds = self.model.predict_proba(X)
            if self.task_type == "binary" and preds.ndim == 2:
                return preds[:, 1]
            elif self.task_type == "multiclass":
                return preds
        if hasattr(self.model, 'predict'):
            return self.model.predict(X)
        raise ValueError(
            "Model does not have predict or predict_proba methods.")

    def _prepare_predictions(self):
        self.train_pred = self._predict(self.dataset.train_x)
        self.test_pred = self._predict(self.dataset.test_x)

    def _threshold_preds(self, preds, threshold):
        if self.task_type == "binary":
            preds = np.array(preds)
            if preds.ndim == 1:
                if set(np.unique(preds)) <= {0, 1}:
                    return preds.astype(int)
                return (preds >= threshold).astype(int)
            elif preds.ndim == 2:
                return (preds[:, 1] >= threshold).astype(int)
        elif self.task_type == "multiclass":
            preds = np.array(preds)
            if preds.ndim == 1:
                return preds
            elif preds.ndim == 2:
                return np.argmax(preds, axis=1)
        return preds

    def _calc_metric(self, y_true, y_pred, metric, threshold=0.5):
        m = metric.lower()
        if self.task_type in ["binary", "multiclass"]:
            if m == 'accuracy':
                return accuracy_score(y_true, self._threshold_preds(y_pred, threshold))
            elif m == 'precision':
                return precision_score(y_true, self._threshold_preds(y_pred, threshold), average='weighted', zero_division=0)
            elif m == 'recall':
                return recall_score(y_true, self._threshold_preds(y_pred, threshold), average='weighted', zero_division=0)
            elif m == 'f1':
                return f1_score(y_true, self._threshold_preds(y_pred, threshold), average='weighted', zero_division=0)
            elif m == 'auc':
                if self.task_type == "binary":
                    return roc_auc_score(y_true, y_pred)
                elif self.task_type == "multiclass":
                    classes = np.unique(self.dataset.train_y)
                    y_true_bin = label_binarize(y_true, classes=classes)
                    if y_pred.ndim == 1:
                        raise ValueError(
                            "For multiclass AUC, y_pred must be probability matrix.")
                    return roc_auc_score(y_true_bin, y_pred, multi_class='ovr')
        elif self.task_type == "regression":
            if m == 'mae':
                return mean_absolute_error(y_true, y_pred)
            elif m == 'rmse':
                return np.sqrt(mean_squared_error(y_true, y_pred))
            elif m == 'r2':
                return r2_score(y_true, y_pred)
        warnings.warn(
            f"Metric '{metric}' not supported for task '{self.task_type}'")
        return None

    def diagnose_accuracy_table(self, metric='auc', threshold=0.5):
        """Generate accuracy/metric table for train vs test."""
        tr = self._calc_metric(self.dataset.train_y,
                               self.train_pred, metric, threshold)
        te = self._calc_metric(self.dataset.test_y,
                               self.test_pred, metric, threshold)
        table = pd.DataFrame(
            {'Dataset': ['Train', 'Test'], metric.upper(): [tr, te]})
        return DiagnoseResult(table, {}, metric, threshold)

    def diagnose_slicing_accuracy(self, features, method='uniform', bins=5, metric='auc', threshold=0.5):
        """Slice data and compute metrics per bin."""
        feat_res, rows = {}, []
        preds_full = self.test_pred

        for feature_tuple in (features if isinstance(features, (list, tuple)) else [(features,)]):
            feature = feature_tuple[0]
            df = pd.concat(
                [self.dataset.test_x, self.dataset.test_y.rename('target')], axis=1)

            if metric.lower() != 'auc':
                df['pred'] = self._threshold_preds(preds_full, threshold)

            # Bin strategy
            if method == 'uniform':
                df['bin'] = pd.cut(df[feature], bins=bins, include_lowest=True)
            elif method == 'quantile':
                df['bin'] = pd.qcut(df[feature], q=bins, duplicates='drop')
            elif method == 'xgb':
                bst = xgb.XGBClassifier(
                    use_label_encoder=False, eval_metric='logloss', n_estimators=50)
                bst.fit(self.dataset.train_x[[feature]], self.dataset.train_y)
                df['bin'] = pd.cut(bst.predict_proba(df[[feature]])[
                                   :, 1], bins=bins, include_lowest=True)
            else:
                raise ValueError(f"Unknown method '{method}'.")

            df['bin'] = pd.Categorical(
                df['bin'], categories=df['bin'].cat.categories, ordered=True)

            scores = []
            for b, group in df.groupby('bin', dropna=False):
                if group.empty:
                    scores.append({'bin': b, 'score': 0.0, 'size': 0})
                    continue
                try:
                    score_val = self._calc_metric(group['target'],
                                                  preds_full[group.index] if metric.lower(
                    ) == 'auc' else group['pred'],
                        metric, threshold)
                except Exception:
                    score_val = 0.0
                scores.append(
                    {'bin': b, 'score': score_val, 'size': len(group)})

            bs = pd.DataFrame(scores)
            feat_res[feature] = {
                'bin_scores': bs,
                'bin_counts': df['bin'].value_counts().to_dict(),
                'all_bins': df['bin'].cat.categories.tolist()
            }

            for s in scores:
                rows.append({'Feature': feature, 'Bin': str(
                    s['bin']), 'Size': s['size'], metric.upper(): s['score']})

        return DiagnoseResult(pd.DataFrame(rows), feat_res, metric, threshold)
