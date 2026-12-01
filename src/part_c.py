import pandas as pd
import numpy as np
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import clone

subs = pd.read_csv(
    "../data/clean/subscribers.csv"
)

X = subs[
    [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]
]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    print(
        k,
        round(kmeans.inertia_, 1),
        round(
            silhouette_score(
                X_scaled,
                labels
            ),
            3
        )
    )
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)

print(
    subs["segment_id"]
    .value_counts()
    .sort_index()
)
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)
print(
    subs.groupby("segment_id")[[
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr",
        "churned"
    ]]
    .mean()
    .round(2)
)

segment_names = {
    0: "Budget Users",
    1: "Family Viewers",
    2: "Premium Customers",
    3: "At-Risk New Subscribers"
}
subs["segment_name"] = subs["segment_id"].map(segment_names)



os.makedirs("../outputs", exist_ok=True)

subs[[
    "subscriber_id",
    "segment_id",
    "segment_name"
]].to_csv(
    "../outputs/segments.csv",
    index=False
)

print(
    subs["segment_name"].value_counts()
)
import numpy as np

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

new_scaled = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

print("\nDistances:")
print(distances)

nearest = np.argmin(distances)

print("Nearest Segment:", nearest)

print(
    "KMeans Predict:",
    kmeans.predict(new_scaled)[0]
)
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subs["segment_id"] = kmeans.fit_predict(X_scaled)

print(
    subs["segment_id"]
    .value_counts()
    .sort_index()
)
profile = (
    subs.groupby("segment_id")
    .agg({
        "tenure_months": "mean",
        "hours_watched_per_week": "mean",
        "monthly_recharge_inr": "mean",
        "churned": "mean"
    })
)

print(profile.round(2))
segment_names = {
    0: "Budget Loyalists",
    1: "Family Viewers",
    2: "Premium Subscribers",
    3: "At-Risk Newcomers"
}

subs["segment_name"] = subs["segment_id"].map(
    segment_names
)
os.makedirs("../outputs", exist_ok=True)

subs[
    [
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]
].to_csv(
    "../outputs/segments.csv",
    index=False
)

print("segments.csv saved")
corr_cols = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

corr_matrix = subs[corr_cols].corr()

print("\nCORRELATION MATRIX")
print(corr_matrix.round(3))
non_churn = subs[subs["churned"] == 0]

print(len(non_churn))
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = non_churn[features]

y = non_churn["next_cycle_recharge_inr"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(len(X_train), len(X_test))
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            features
        )
    ]
)
lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

lr_model.fit(X_train, y_train)

pred = lr_model.predict(X_test)

print("Linear R2:", round(r2_score(y_test, pred), 3))
print("Linear MAE:", round(mean_absolute_error(y_test, pred), 2))
ridge = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge,
    {
        "model__alpha": [0.01, 0.1, 1, 10, 100]
    },
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

print("Best Ridge:")
print(ridge_grid.best_params_)
print(round(ridge_grid.best_score_, 3))
best_ridge = ridge_grid.best_estimator_

pred = best_ridge.predict(X_test)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

print("R2:",
      round(r2_score(y_test, pred), 3))

print("MAE:",
      round(mean_absolute_error(y_test, pred), 2))

print("RMSE:",
      round(
          mean_squared_error(
              y_test,
              pred
          ) ** 0.5,
          2
      ))
lasso = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso,
    {
        "model__alpha": [
            0.001,
            0.01,
            0.1,
            0.5,
            1,
            2,
            3,
            10,
            30,
            100
        ]
    },
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

print("Best Lasso:")
print(lasso_grid.best_params_)
print(round(lasso_grid.best_score_, 3))
best_lasso = lasso_grid.best_estimator_

coef = best_lasso.named_steps["model"].coef_

for feat, c in zip(features, coef):
    print(feat, round(c, 4))
linear_coefs = []
ridge_coefs = []

for k in range(5):

    sample_idx = X_train.sample(
        frac=0.8,
        random_state=k
    ).index

    X_sub = X_train.loc[sample_idx]
    y_sub = y_train.loc[sample_idx]
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    lr.fit(X_sub, y_sub)

    linear_coefs.append(
        lr.named_steps["model"].coef_[2]
    )

    ridge30 = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge30.fit(X_sub, y_sub)

    ridge_coefs.append(
        ridge30.named_steps["model"].coef_[2]
    )
print(
    "Linear Std:",
    round(np.std(linear_coefs, ddof=0), 2)
)

print(
    "Ridge Std:",
    round(np.std(ridge_coefs, ddof=0), 2)
)
# ==========================
# REVENUE AT RISK
# ==========================

scores = pd.read_csv("../outputs/test_scores.csv")

segments = pd.read_csv("../outputs/segments.csv")

scores = scores.merge(
    subs[["subscriber_id", "churned"]],
    on="subscriber_id",
    how="left"
)

scores = scores.merge(
    segments,
    on="subscriber_id",
    how="left"
)

test_subs = subs[
    subs["subscriber_id"].isin(scores["subscriber_id"])
].copy()

ridge_pred = best_ridge.predict(
    test_subs[features]
)

scores["predicted_next_recharge_inr"] = ridge_pred

scores["revenue_at_risk_inr"] = (
    scores["churn_probability"]
    * scores["predicted_next_recharge_inr"]
)

priority = scores.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)
priority["churned"] = priority["churned_x"]

priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

priority.to_csv(
    "../outputs/retention_priority.csv",
    index=False
)

print("\nTOP 15 REVENUE AT RISK")

print(
    priority[
        [
            "subscriber_id",
            "revenue_at_risk_inr"
        ]
    ]
)

print(
    "\nTotal Revenue At Risk:",
    round(
        priority["revenue_at_risk_inr"].sum(),
        2
    )
)

print(
    "Actual Churners in Top 15:",
    priority["churned"].sum()
)