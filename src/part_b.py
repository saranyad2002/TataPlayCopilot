import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
...

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from features import build_features

subs = pd.read_csv(
    "../data/clean/subscribers.csv"
)

recharges = pd.read_csv(
    "../data/clean/recharges.csv"
)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

df = build_features(
    subs,
    recharges
)

print(df.shape)

print(
    "Missing recency:",
    df["recency_days"].isna().sum()
)

print(
    "Churners:",
    df["churned"].sum()
)

print(
    "Rate:",
    round(
        df["churned"].mean()*100,
        2
    )
)
y = df["churned"]

X = df.drop(columns=["churned"])

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval,
    y_trainval,
    test_size=0.25,
    random_state=42,
    stratify=y_trainval
)

print(len(X_train), len(X_val), len(X_test))

print(y_train.sum(), y_val.sum(), y_test.sum())

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

preprocessor.fit(X_train)

transformed = preprocessor.transform(X_train)

print("Output features:", transformed.shape[1])

baseline_pred = [0] * len(y_val)

print(
    "Baseline Accuracy:",
    accuracy_score(y_val, baseline_pred)
)

print(
    "Baseline F1:",
    f1_score(y_val, baseline_pred)
)
log_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

log_model.fit(X_train, y_train)

pred = log_model.predict(X_val)

print("\nLOGISTIC REGRESSION")

print("Accuracy:", round(accuracy_score(y_val, pred), 3))
print("Precision:", round(precision_score(y_val, pred), 3))
print("Recall:", round(recall_score(y_val, pred), 3))
print("F1:", round(f1_score(y_val, pred), 3))

tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

train_pred = tree_model.predict(X_train)
val_pred = tree_model.predict(X_val)

print("\nDECISION TREE")

print(
    "Train Accuracy:",
    round(accuracy_score(y_train, train_pred), 3)
)

print(
    "Validation F1:",
    round(f1_score(y_val, val_pred), 3)
)
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model",
     RandomForestClassifier(
         n_estimators=100,
         random_state=42
     ))
])

rf_model.fit(X_train, y_train)

train_pred = rf_model.predict(X_train)
val_pred = rf_model.predict(X_val)

print("\nRANDOM FOREST")

print(
    "Train Accuracy:",
    round(accuracy_score(y_train, train_pred), 3)
)

print(
    "Validation F1:",
    round(f1_score(y_val, val_pred), 3)
)
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

log_grid = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

grid_log = GridSearchCV(
    log_grid,
    {
        "model__C": [0.01, 0.1, 1, 10, 100]
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

grid_log.fit(X_train, y_train)

print("\nBEST LOGISTIC")

print(grid_log.best_params_)
print(grid_log.best_score_)

rf_grid = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

grid_rf = GridSearchCV(
    rf_grid,
    {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    },
    cv=cv,
    scoring="f1",
    n_jobs=-1
)

grid_rf.fit(X_train, y_train)

print("\nBEST RANDOM FOREST")
print(grid_rf.best_params_)
print(grid_rf.best_score_)

def threshold_cost(y_true, probs, threshold):

    pred = (probs >= threshold).astype(int)

    fp = ((pred == 1) & (y_true == 0)).sum()
    fn = ((pred == 0) & (y_true == 1)).sum()

    return 300 * fp + 1200 * fn

best_log = grid_log.best_estimator_

val_probs = best_log.predict_proba(X_val)[:, 1]

best_threshold = None
best_cost = float("inf")

for t in np.arange(0.10, 0.95, 0.05):

    cost = threshold_cost(
        y_val,
        val_probs,
        t
    )

    if cost < best_cost:
        best_cost = cost
        best_threshold = t

print("Best Threshold:", best_threshold)
print("Validation Cost:", best_cost)
test_probs = best_log.predict_proba(X_test)[:, 1]

test_pred = (
    test_probs >= best_threshold
).astype(int)

from sklearn.metrics import confusion_matrix

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_pred
).ravel()

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print(
    "Precision:",
    round(precision_score(y_test, test_pred), 3)
)

print(
    "Recall:",
    round(recall_score(y_test, test_pred), 3)
)

print(
    "F1:",
    round(f1_score(y_test, test_pred), 3)
)

test_cost = (
    300 * fp +
    1200 * fn
)

print("Cost:", test_cost)

os.makedirs("../outputs", exist_ok=True)

joblib.dump(
    best_log,
    "../outputs/churn_model.joblib"
)

scores = pd.DataFrame({
    "subscriber_id": X_test["subscriber_id"],
    "churn_probability": test_probs,
    "churned": y_test
})

scores.to_csv(
    "../outputs/test_scores.csv",
    index=False
)

print("Files saved successfully")