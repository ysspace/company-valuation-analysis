"""Evaluate a chronological forecast of next-quarter standalone revenue."""

from pathlib import Path
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from .panel import KEY


FEATURES = [
    "quarter", "log_sales", "previous_growth", "operating_margin", "debt_ratio",
    "market_return", "log_volume", "patent_filings", "review_count", "mean_review_rating",
    "mean_review_length",
]
PROFILE = ["log_sales", "operating_margin", "debt_ratio", "market_return", "patent_filings", "review_count"]


def model_frame(panel):
    panel = panel.sort_values(KEY).copy()
    if panel.duplicated(KEY).any():
        raise ValueError("Panel contains duplicate company-quarter keys")
    by_company = panel.groupby("company")
    quarter_id = panel["year"] * 4 + panel["quarter"]
    previous_is_adjacent = quarter_id.groupby(panel["company"]).diff().eq(1)
    next_is_adjacent = quarter_id.groupby(panel["company"]).diff(-1).eq(-1)
    panel["target_year"] = by_company["year"].shift(-1).where(next_is_adjacent)
    panel["target_quarter"] = by_company["quarter"].shift(-1).where(next_is_adjacent)
    panel["next_sales"] = by_company["sales"].shift(-1).where(next_is_adjacent)
    nonnegative_sales = panel["sales"].where(panel["sales"].ge(0))
    panel["log_sales"] = np.log1p(nonnegative_sales)
    panel["previous_growth"] = panel["log_sales"].groupby(panel["company"]).diff().where(previous_is_adjacent)
    panel["operating_margin"] = panel["operating_profit"].div(panel["sales"].where(panel["sales"].ne(0)))
    panel["debt_ratio"] = panel["liabilities"].div(panel["assets"].where(panel["assets"].ne(0)))
    panel["log_volume"] = np.log1p(panel["volume"].where(panel["volume"].ge(0)))
    next_log_sales = np.log1p(panel["next_sales"].where(panel["next_sales"].ge(0)))
    panel["target"] = next_log_sales - panel["log_sales"]
    return panel.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])


def fit_catboost(train):
    model = CatBoostRegressor(
        iterations=400, learning_rate=0.04, depth=5, verbose=False,
        random_seed=42, thread_count=4, allow_writing_files=False,
    )
    return model.fit(train[FEATURES].astype(float), train["target"])


def cluster_labels(train):
    profiles = train.groupby("company")[PROFILE].median().dropna(axis=1, how="all")
    profiles = profiles.fillna(profiles.median())
    if len(profiles.drop_duplicates()) < 3:
        return pd.Series(0, index=profiles.index)
    scaled = StandardScaler().fit_transform(profiles)
    return pd.Series(KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(scaled), index=profiles.index)


def score(actual, predicted, current):
    return {
        "mae_krw": float(mean_absolute_error(actual, predicted)),
        "rmse_krw": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
        "direction_accuracy": float(np.mean(np.sign(actual - current) == np.sign(predicted - current))),
    }


def evaluate(panel, test_year, output_dir):
    frame = model_frame(panel)
    train = frame.loc[frame["target_year"].lt(test_year)].copy()
    test = frame.loc[frame["target_year"].eq(test_year)].copy()
    if train.empty or test.empty:
        raise ValueError("Choose a test year with observed targets and earlier training targets")
    labels = cluster_labels(train)
    train["cluster"] = train["company"].map(labels)
    test["cluster"] = test["company"].map(labels)

    global_model = fit_catboost(train)
    test["global_log_growth"] = global_model.predict(test[FEATURES].astype(float))
    test["cluster_log_growth"] = test["global_log_growth"]
    fitted_clusters = []
    for cluster, subset in train.groupby("cluster"):
        match = test["cluster"].eq(cluster)
        if len(subset) < 30 or not match.any():
            continue
        local_model = fit_catboost(subset)
        test.loc[match, "cluster_log_growth"] = local_model.predict(test.loc[match, FEATURES].astype(float))
        fitted_clusters.append(int(cluster))

    predictions = test[KEY + ["target_year", "target_quarter", "sales", "next_sales"]].copy()
    predictions[["target_year", "target_quarter"]] = predictions[["target_year", "target_quarter"]].astype(int)
    predictions["baseline_sales"] = predictions["sales"]
    for variant in ("global", "cluster"):
        predictions[f"{variant}_sales"] = np.expm1(test["log_sales"] + test[f"{variant}_log_growth"]).clip(lower=0)

    metrics = {
        "test_year": test_year, "training_rows": len(train), "test_rows": len(test),
        "training_companies": int(train["company"].nunique()), "test_companies": int(test["company"].nunique()),
        "fitted_clusters": fitted_clusters,
        "models": {
            name: score(predictions["next_sales"], predictions[f"{name}_sales"], predictions["sales"])
            for name in ("baseline", "global", "cluster")
        },
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "holdout_predictions.csv", index=False)
    (output_dir / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
