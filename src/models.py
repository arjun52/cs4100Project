"""Model definitions. All models expose predict_proba; column 1 is P(illicit)."""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 0

MODEL_LABELS = {
    "majority": "Majority class (always licit)",
    "logreg": "Logistic regression",
    "logreg_cw": "Logistic regression (class-weighted)",
    "rf": "Random forest",
    "xgb": "XGBoost",
}

# Hyperparameters, reported in the methods section.
RF_PARAMS = dict(n_estimators=100, max_features="sqrt", n_jobs=-1)
XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.1,
                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                  eval_metric="logloss", n_jobs=-1)


def make_model(name, seed=SEED):
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        # Features have very different scales, so standardize before the
        # linear model (fit on training data only, inside the pipeline).
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=5000))
    if name == "logreg_cw":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=5000,
                                                class_weight="balanced"))
    if name == "rf":
        return RandomForestClassifier(random_state=seed, **RF_PARAMS)
    if name == "xgb":
        return XGBClassifier(random_state=seed, **XGB_PARAMS)
    raise ValueError(f"unknown model {name}")


def fit(model, X, y, sample_weight=None):
    if sample_weight is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):  # sklearn Pipeline: route weight to last step
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight":
                                  sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def scores(model, X):
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:  # degenerate model that only saw one class
        return proba[:, 0] * (model.classes_[0] == 1)
    return proba[:, 1]


def train_and_score(name, train_df, test_df, features, sample_weight=None):
    model = make_model(name)
    fit(model, train_df[features], train_df["y"].to_numpy(), sample_weight)
    return model, scores(model, test_df[features])
