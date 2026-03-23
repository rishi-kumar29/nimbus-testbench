# ============================================================
# German Credit Risk Example with WeaknessDetectionMoE (Fixed)
# ============================================================
from mixture_of_experts import WeaknessDetectionMoE, WeaknessComparison
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import sys

# Ensure package root (nimbus/models) is on sys.path so we can import `mixture_of_experts`
_THIS_FILE = Path(__file__).resolve()
_PKG_ROOT = _THIS_FILE.parent.parent  # .../nimbus/models
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

# Import your module

# ------------------------------------------------------------
# 1. Load German Credit dataset
# ------------------------------------------------------------
# Make sure to place Credit_Risk_Data.csv in the package root (nimbus/models)
_DATA_PATH = "/Users/vimalvatsa/Documents/nimbus_testbench/models/Credit_Risk_Data.csv"
df = pd.read_csv(_DATA_PATH)

# Check target column
target = "credit_risk"  # Adjust if different; here good/bad
# binary encoding: 1=bad, 0=good
y = df[target].apply(lambda x: 1 if x == "bad" else 0)
X = df.drop(columns=[target])

# ------------------------------------------------------------
# 1a. Encode categorical/object columns
# ------------------------------------------------------------
X_encoded = X.copy()
cat_cols = X_encoded.select_dtypes(include=['object']).columns.tolist()

# Label encode all categorical columns
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col])
    label_encoders[col] = le  # save for test set if needed

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, stratify=y, random_state=42
)

# ------------------------------------------------------------
# 2. Train multiple models wrapped with WeaknessDetectionMoE
# ------------------------------------------------------------
wd_lgbm = WeaknessDetectionMoE(
    base_estimator=LGBMClassifier(random_state=42)
).fit(X_train, y_train)

wd_xgb = WeaknessDetectionMoE(
    base_estimator=XGBClassifier(
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    )
).fit(X_train, y_train)

wd_lr = WeaknessDetectionMoE(
    base_estimator=LogisticRegression(max_iter=2000)
).fit(X_train, y_train)

models = {
    "LightGBM": wd_lgbm,
    "XGBoost": wd_xgb,
    "LogisticRegression": wd_lr
}

tsc = WeaknessComparison(models=models)

# ------------------------------------------------------------
# 3. Compare slicing accuracy (numeric feature)
# ------------------------------------------------------------
numeric_feature = "duration"  # Example numeric feature
res_slicing = tsc.compare_slicing_accuracy(
    X_test, y_test,
    features=numeric_feature,
    method="quantile", bins=10, metric="AUC", threshold=0.65
)
print("Slicing Accuracy Comparison (Numeric Feature):")
print(res_slicing.table.head())
# res_slicing.plot().show()

# ------------------------------------------------------------
# 4. Compare slicing accuracy (categorical feature)
# ------------------------------------------------------------
categorical_feature = "credit_history"  # use the real column name
res_cat = tsc.compare_slicing_accuracy(
    X_test, y_test,
    features=categorical_feature,
    metric="AUC", threshold=0.6
)

print("Slicing Accuracy Comparison (Categorical Feature):")
print(res_cat.table.head())
# res_cat.plot().show()

# ------------------------------------------------------------
# 5. Compare Residual Feature Importance
# ------------------------------------------------------------
res_fi = tsc.compare_residual_fi(X_test, y_test)
print("Residual Feature Importance Comparison:")
print(res_fi.table.head())
# res_fi.plot().show()

# ------------------------------------------------------------
# 6. Compare Data Drift (PSI)
# ------------------------------------------------------------
features_for_drift = ["duration", "amount", "age"]  # Example numeric features
res_drift = tsc.compare_data_drift(
    X_test, y_test,
    features=features_for_drift,
    distance_metric="PSI",
    psi_method="quantile", psi_bins=10
)
print("Data Drift Comparison:")
print(res_drift.table.head())
# res_drift.plot().show()

# ============================================================
# 7. Direct Diagnostics on a Single Model
# ============================================================
ts = WeaknessDetectionMoE(
    base_estimator=LGBMClassifier(random_state=42),
    bins=10, threshold=0.65
).fit(X_encoded, y)

# Residual Feature Importance
res = ts.diagnose_residual_fi(X_encoded, y)
print("Residual FI (single model):")
print(res.table.head())
# res.plot().show()

# Single numeric feature slicing
res = ts.diagnose_slicing_accuracy(
    X_encoded, y, features=("duration",), method="uniform", bins=10, metric="AUC"
)
print("Slicing Accuracy (duration):")
print(res.table)
# res.plot(("summary", "duration")).show()

# Multi-feature slicing
res = ts.diagnose_slicing_accuracy(
    X_encoded, y,
    features=(("amount",), ("age",), ("duration",)),
    method="quantile", bins=10
)
print("Multi-feature slicing:")
print(res.table)

# 2-feature interaction
res = ts.diagnose_slicing_interaction(
    X_encoded, y, "duration", "amount", method="uniform", bins=10
)
print("2-feature interaction slicing:")
print(res.table)
# res.plot().show()

# Data Drift (Weak vs Rest)
drift = ts.data_drift_test(
    X_encoded, y,
    features=["duration", "amount", "age"],
    psi_method="uniform", psi_bins=10,
    method_for_weak="uniform", weak_bins=10
)
print("Data Drift (single model):")
print(drift.table.head())
# drift.plot("summary").show()
# drift.plot(("density", "duration")).show()
