import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ================================================================
# 1. Load Breast Cancer Dataset
# ================================================================
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["Target"] = data.target

df_class = df.copy()

# ================================================================
# 2. Scale data (IMPORTANT FIX)
# ================================================================
X = df_class.drop(columns=["Target"])
y = df_class["Target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Replace data with scaled values so framework gets same input
df_class_scaled = df_class.copy()
df_class_scaled[X.columns] = X_scaled

# ================================================================
# 3. Train model (model4)
# ================================================================
model4 = LogisticRegression(max_iter=1000)
model4.fit(X_scaled, y)

# ================================================================
# 4. Config
# ================================================================
config = {
    "score_range": (300, 900),
    "score_bins": 5,
    "base_score": 600,
    "pdo": 20
}

# ================================================================
# 5. Import Framework
# ================================================================
from Backtesting_framework import BacktestingFramework

# ================================================================
# 6. Run Framework (USE SCALED DATA)
# ================================================================
framework = BacktestingFramework(
    model=model4,
    data=df_class_scaled,   # <--- FIXED
    model_type='classification',
    sub_technique='rank_order',
    target_col='Target',
    config=config
)

print("\n===== FRAMEWORK OUTPUT =====")
framework.show()

print("\n===== DISPLAYING PLOTS =====")
framework.plot()
