import sys, os
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
sys.path.extend([PARENT, ROOT])
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from robustness_testing.main import RobustnessTesting

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

# -------------------
# 1. Load dataset
# -------------------
df_path = os.path.join(BASE_DIR, "..", "dataset", "Salary_dataset.csv")
iris_data = pd.read_csv(os.path.abspath(df_path))

X = iris_data.drop('Salary', axis=1)
y = iris_data['Salary']

le = LabelEncoder()
y = le.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=101)

# Define regression models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "Support Vector Regressor": SVR(),
    "K-Nearest Neighbors": KNeighborsRegressor(),
    "XGBoost": XGBRegressor(random_state=42)
}

# Train & evaluate
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append([name, mae, rmse, r2])

results_df = pd.DataFrame(results, columns=["Model", "MAE", "RMSE", "R2"])
# print("\nSummary of Model Performance:\n", results_df.sort_values(by="R2", ascending=False))

# Pick a model for robustness testing
model = models["Support Vector Regressor"]
model.fit(X_train, y_train)

X_test = pd.DataFrame(X_test, columns=X_train.columns)


tester = RobustnessTesting(model, X_test, y_test, task_type="regression")

robust_results = tester.run_selected_robustness_tests(
    test_types=["Gaussian Noise Regression Test"],
    metrics=["R2", "MSE"]
)
print(robust_results.keys())

print(
    robust_results[robust_results["Test Type"] == "Gaussian Noise Regression Test"]
)

tester.plot_impact(test_type="Gaussian Noise Regression Test", metric=None)

