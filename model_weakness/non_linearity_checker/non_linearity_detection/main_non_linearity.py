from sdk.nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection.classification_checker import ClassificationChecker
from sdk.nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection.regression_checker import RegressionChecker
from sdk.nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection.timeseries_checker import TimeSeriesChecker

class NonLinearityChecker:
    def __init__(self, model, data, features, target_col, model_type="classification", sub_technique=None, config=None):
        self.model = model
        self.data = data
        self.features = features
        self.target_col = target_col
        self.model_type = model_type.lower()
        self.sub_technique = sub_technique

        self.valid_sub_techniques = {
            "classification": [
                "correlation_analysis",
                "logistic_regression_plots",
                "logodds_plot"
            ],
            "regression": [
                "correlation_analysis_reg",
                "scatter_plots",
                "residual_plots",
                "cr_plots"
            ],
            "timeseries": [
                "bds_test",
                "scatter_with_linear_fit",
                "residual_plot"
            ]
        }

        # Validate sub_technique
        if sub_technique is not None:
            if isinstance(sub_technique, str):
                sub_technique = [sub_technique]  # Convert single string to list
            if not isinstance(sub_technique, list):
                raise ValueError("sub_technique must be a string or a list of strings")
            invalid_techniques = [t for t in sub_technique if t not in self.valid_sub_techniques.get(self.model_type, [])]
            if invalid_techniques:
                raise ValueError(
                    f"Invalid sub_technique(s) for {self.model_type}: {invalid_techniques}. "
                    f"Valid options are: {self.valid_sub_techniques[self.model_type]}"
                )
            
        # Define default configurations for each model type, including used parameters
        self.default_configs = {
            "classification": {
                'n_bins': 10,  # Used in logodds_plot
                'alpha': 0.05,  # Used in correlation_analysis
                'min_data_points': 3,  # Used in correlation_analysis
                'corr_threshold': 0.2,  # Used in correlation_analysis
                'diff_threshold': 0.2  # Used in correlation_analysis
            },
            "regression": {
                'smooth_k': -1,  # Used in cr_plots
                'alpha': 0.05,  # Used in correlation_analysis_reg
                'min_data_points': 3,  # Used in correlation_analysis_reg
                'corr_threshold': 0.2,  # Used in correlation_analysis_reg
                'diff_threshold': 0.2  # Used in correlation_analysis_reg
            },
            "timeseries": {
                'residual_plot': True,  # Used in residual_plot
                'bds_test': True,       # Used in bds_test
                'embedding_dim': 2,     # Used in bds_test
                'epsilon': 0.5          # Used in bds_test
            }
        }
        
        # Use provided config or default config for the model type
        self.config = config if config is not None else self.default_configs.get(self.model_type, {})

        if self.model_type == "classification":
            self.checker = ClassificationChecker(model, data, features, target_col,sub_technique, self.config)
            # Expose all wrapped methods directly
            for attr in dir(self.checker):
                if not attr.startswith("_"):      # ignore private
                    obj = getattr(self.checker, attr)
                    if callable(obj):             # only expose methods
                        setattr(self, attr, obj)

        elif self.model_type == "regression":
            self.checker = RegressionChecker(model, data, features, target_col,sub_technique, self.config)
            # expose all methods directly from checker
            for attr in dir(self.checker):
                if not attr.startswith("_"):
                    obj = getattr(self.checker, attr)
                    setattr(self, attr, obj)

        elif self.model_type == "timeseries":
            self.checker = TimeSeriesChecker(model, data, features, target_col,sub_technique, self.config)
            # expose all methods directly from checker
            for attr in dir(self.checker):
                if not attr.startswith("_"):
                    obj = getattr(self.checker, attr)
                    setattr(self, attr, obj)

        else:
            raise ValueError("model_type must be 'classification', 'regression', or 'timeseries'")

    def run_all(self):
        return self.checker.run_all()
