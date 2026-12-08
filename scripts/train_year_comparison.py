"""Train four fixed models and evaluate them on the full 2014 holdout."""

import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

ROOT = Path(__file__).resolve().parents[1]
TRAIN_YEARS = (2011, 2012, 2013, 2015)
TEST_YEARS = (2014,)
SEED = 276
MODELS = {
    "ols": "OLS",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "mlp": "MLP",
}


def main():
    out = ROOT / "runs/keras/year-comparison-2014"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choices = json.loads((ROOT / "configs/fixed_models.json").read_text())
    train = load_years(ROOT, TRAIN_YEARS)
    test = load_years(ROOT, TEST_YEARS)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    print(f"Training Set: {', '.join(map(str, TRAIN_YEARS))} ({len(train)} samples)")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"Test Set: {', '.join(map(str, TEST_YEARS))} ({len(test)} samples)")
    print(f"X_test: {X_test.shape}")
    print(f"y_test: {y_test.shape}")

    predictions = test[["row_id", "year", TARGET]].copy()
    rows = []
    for key, label in MODELS.items():
        choice = choices[key]
        model = build_model(choice["model"], choice["params"], SEED)
        print(f"Training {label}...", flush=True)
        with threadpool_limits(limits=1):
            start = perf_counter()
            model.fit(X_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(X_train)
            test_prediction = model.predict(X_test)

        row = {"Model": label}
        for split, actual, predicted in (
            ("Train", y_train, train_prediction),
            ("Test", y_test, test_prediction),
        ):
            scores = regression_metrics(actual, predicted)
            row[f"{split} RMSE"] = scores["rmse"]
            row[f"{split} MAE"] = scores["mae"]
            row[f"{split} R²"] = scores["r2"]
        row["Training Time (s)"] = elapsed
        rows.append(row)
        predictions[key] = test_prediction

    metrics = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    print(metrics.to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
