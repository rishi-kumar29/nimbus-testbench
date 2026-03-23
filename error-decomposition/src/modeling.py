from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_monotone_constraints(n_features, raw):
    mono = [int(x.strip()) for x in raw.strip("()").split(",")]
    if len(mono) < n_features:
        mono += [0] * (n_features - len(mono))
    return tuple(mono[:n_features])


def train_classification_model(X, y, model_name, monotone_constraints=None):
    model_name = model_name.lower()

    if model_name == "xgb":
        model = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            monotone_constraints=monotone_constraints,
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        )

    elif model_name == "logistic":
        model = LogisticRegression(
            max_iter=500,
            solver="lbfgs"
        )

    else:
        raise ValueError(
            "Unsupported MODEL_NAME for classification. "
            "Use: xgb | rf | logistic"
        )

    model.fit(X, y)
    return model
