import numpy as np
from warnings import warn

from ..transformer import Transformer
from ...metrics import utils
from ...metrics import BinaryLabelDatasetMetric, ClassificationMetric


class RejectOptionClassification(Transformer):

    def __init__(self, unprivileged_groups, privileged_groups,
                 low_class_thresh=0.01, high_class_thresh=0.99,
                 num_class_thresh=100, num_ROC_margin=50,
                 metric_name="Statistical parity difference",
                 metric_ub=0.05, metric_lb=-0.05):

        super().__init__(unprivileged_groups=unprivileged_groups,
                         privileged_groups=privileged_groups,
                         low_class_thresh=low_class_thresh,
                         high_class_thresh=high_class_thresh,
                         num_class_thresh=num_class_thresh,
                         num_ROC_margin=num_ROC_margin,
                         metric_name=metric_name)

        allowed_metrics = ["Statistical parity difference",
                           "Average odds difference",
                           "Equal opportunity difference"]

        if metric_name not in allowed_metrics:
            raise ValueError("metric_name must be one of: " + str(allowed_metrics))

        self.unprivileged_groups = unprivileged_groups
        self.privileged_groups = privileged_groups

        self.low_class_thresh = low_class_thresh
        self.high_class_thresh = high_class_thresh
        self.num_class_thresh = num_class_thresh
        self.num_ROC_margin = num_ROC_margin
        self.metric_name = metric_name
        self.metric_ub = metric_ub
        self.metric_lb = metric_lb

        self.classification_threshold = None
        self.ROC_margin = None

    def fit(self, dataset_true, dataset_pred):

        total_points = self.num_class_thresh * self.num_ROC_margin
        fair_metric_arr = np.zeros(total_points)
        balanced_acc_arr = np.zeros(total_points)
        ROC_margin_arr = np.zeros(total_points)
        class_thresh_arr = np.zeros(total_points)

        cnt = 0

        for class_thresh in np.linspace(self.low_class_thresh,
                                        self.high_class_thresh,
                                        self.num_class_thresh):

            self.classification_threshold = class_thresh

            if class_thresh <= 0.5:
                low_ROC_margin = 0.0
                high_ROC_margin = class_thresh
            else:
                low_ROC_margin = 0.0
                high_ROC_margin = 1.0 - class_thresh

            for ROC_margin in np.linspace(low_ROC_margin,
                                          high_ROC_margin,
                                          self.num_ROC_margin):

                self.ROC_margin = ROC_margin

                dataset_transf_pred = self.predict(dataset_pred)

                metric_pred = BinaryLabelDatasetMetric(
                                dataset_transf_pred,
                                unprivileged_groups=self.unprivileged_groups,
                                privileged_groups=self.privileged_groups)

                metric_class = ClassificationMetric(
                                dataset_true,
                                dataset_transf_pred,
                                unprivileged_groups=self.unprivileged_groups,
                                privileged_groups=self.privileged_groups)

                ROC_margin_arr[cnt] = ROC_margin
                class_thresh_arr[cnt] = class_thresh
                balanced_acc_arr[cnt] = 0.5 * (
                    metric_class.true_positive_rate() +
                    metric_class.true_negative_rate()
                )

                if self.metric_name == "Statistical parity difference":
                    fair_metric_arr[cnt] = metric_pred.mean_difference()
                elif self.metric_name == "Average odds difference":
                    fair_metric_arr[cnt] = metric_class.average_odds_difference()
                elif self.metric_name == "Equal opportunity difference":
                    fair_metric_arr[cnt] = metric_class.equal_opportunity_difference()

                cnt += 1

        valid = np.logical_and(fair_metric_arr >= self.metric_lb,
                               fair_metric_arr <= self.metric_ub)

        if valid.any():  
            best_local = np.argmax(balanced_acc_arr[valid])
            self.ROC_margin = ROC_margin_arr[valid][best_local]
            self.classification_threshold = class_thresh_arr[valid][best_local]

        else:
            warn("Unable to satisfy fairness constraints. Choosing least biased fallback.")

            closest_to_zero = np.argmin(np.abs(fair_metric_arr))
            self.ROC_margin = ROC_margin_arr[closest_to_zero]
            self.classification_threshold = class_thresh_arr[closest_to_zero]

        return self

    def predict(self, dataset):
        dataset_new = dataset.copy(deepcopy=False)

        fav = dataset.scores > self.classification_threshold
        y_pred = np.where(fav,
                          dataset.favorable_label,
                          dataset.unfavorable_label)

        dataset_new.labels = y_pred

        crit = np.logical_and(
            dataset.scores <= self.classification_threshold + self.ROC_margin,
            dataset.scores > self.classification_threshold - self.ROC_margin
        )

        cond_priv = utils.compute_boolean_conditioning_vector(
                        dataset.protected_attributes,
                        dataset.protected_attribute_names,
                        self.privileged_groups).reshape(-1, 1)

        cond_unpriv = utils.compute_boolean_conditioning_vector(
                        dataset.protected_attributes,
                        dataset.protected_attribute_names,
                        self.unprivileged_groups).reshape(-1, 1)

        dataset_new.labels[np.logical_and(crit, cond_priv)] = dataset.unfavorable_label
        dataset_new.labels[np.logical_and(crit, cond_unpriv)] = dataset.favorable_label

        return dataset_new

    def fit_predict(self, dataset_true, dataset_pred):
        return self.fit(dataset_true, dataset_pred).predict(dataset_pred)