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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# -------------------
# 1. Load dataset
# -------------------
df_path = os.path.join(BASE_DIR, "..", "dataset", "Data_39.csv")
df = pd.read_csv(os.path.abspath(df_path))

# Features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

data = X.copy()
data['target'] = y
data = data.dropna(subset=['target'])
data = data.dropna()

# Remove rare classes
counts = data['target'].value_counts()
rare_classes = counts[counts < 2].index
data = data[~data['target'].isin(rare_classes)]

# Split back into X and y
X_clean = data.drop(columns=['target'])
y_clean = data['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_clean, y_clean, test_size=0.1, random_state=42, stratify=y_clean
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = pd.DataFrame(X_train, columns=X_clean.columns)
X_test = pd.DataFrame(X_test, columns=X_clean.columns)

# Define classifiers
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Support Vector Machine": SVC(probability=True, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42),
    "LightGBM": LGBMClassifier(random_state=42, verbose=-1)
}

# Train & evaluate
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append([name, acc, prec, rec, f1])

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"])
# print("\nSummary of Model Performance:\n", results_df.sort_values(by="F1 Score", ascending=False))

# Pick a trained model for robustness testing
model = models["LightGBM"]

# Create RobustnessTester instance
tester = RobustnessTesting(model, X_test, y_test, task_type="classification")

# Run selected robustness tests
robust_results = tester.run_selected_robustness_tests(
    # features=["ApplicantIncome", "Credit_History", "Loan_Amount_Term"], 
    features=["ApplicantIncome","CoapplicantIncome","LoanAmount"],
    test_types=["Confidence Interval Test"], 
    metrics=["Recall","F1"]
)

print(robust_results)

tester.plot_impact(test_type=None, metric=None)

