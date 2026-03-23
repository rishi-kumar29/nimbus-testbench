from main_non_linearity import NonLinearityChecker
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1️⃣ CLASSIFICATION TEST — BREAST CANCER DATASET
# ============================================================
print("\n================ CLASSIFICATION: BREAST CANCER ================")

breast = load_breast_cancer(as_frame=True)
df_class = breast.frame.copy()
df_class.rename(columns={"target": "Target"}, inplace=True)
class_config = {
        'n_bins': 15,
        'alpha': 0.05,
        'min_data_points': 5,
        'corr_threshold': 0.3,
        'diff_threshold': 0.3
    }

clf_checker = NonLinearityChecker(
        model=LogisticRegression(max_iter=200),
        data=df_class,
        features=["mean radius"],      # you can change feature
        target_col="Target",
        model_type="classification",
        sub_technique=None,
        config=class_config
    )
#clf_checker.run_all()
clf_checker.table()
#clf_checker.plot()


# ============================================================
# 2️⃣ REGRESSION TEST — HOUSE PRICE (CALIFORNIA HOUSING)
# ============================================================
print("\n================ REGRESSION: HOUSE PRICE (CALIFORNIA) ================")

house = fetch_california_housing(as_frame=True)
df_reg = house.frame.copy()
df_reg.rename(columns={"MedHouseVal": "target"}, inplace=True)
reg_config = {
        'smooth_k': 3,
        'alpha': 0.05,
        'min_data_points': 5,
        'corr_threshold': 0.5,
        'diff_threshold': 0.3
    }

reg_checker = NonLinearityChecker(
        model=LinearRegression(),
        data=df_reg,
        features=["MedInc"],      # example feature
        target_col="target",
        model_type="regression",
        sub_technique=None,
        config=reg_config
    )
#reg_checker.run_all()
reg_checker.table()
#reg_checker.plot()

