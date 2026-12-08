"""Evaluate cross-year generalization by holding out each full year in turn."""

import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2011, 2012, 2013, 2014, 2015)
SEED = 276
MODELS = {
    "ols": "OLS",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "mlp": "MLP",
}
SCORES = {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}


def evaluate_year(data, year, choices):
    train = data.loc[data["year"] != year]
    test = data.loc[data["year"] == year]
    # 每一折抽出完整一年；训练集可能含更晚年份，回答的是跨年份迁移问题。
    x_train, y_train = train[FEATURES], train[TARGET]
    x_test, y_test = test[FEATURES], test[TARGET]
    predictions = test[["row_id", "year", TARGET]].copy()
    rows = []

    for key, label in MODELS.items():
        choice = choices[key]
        model = build_model(choice["model"], choice["params"], SEED)
        print(f"Test year {year}: training {label}", flush=True)
        with threadpool_limits(limits=1):
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

        row = {
            "Test Year": year, "Model": label,
            "Training Samples": len(train), "Testing Samples": len(test),
        }
        for split, actual, predicted in (
            ("Train", y_train, train_prediction), ("Test", y_test, test_prediction),
        ):
            scores = regression_metrics(actual, predicted)
            row.update({f"{split} {name}": scores[metric] for metric, name in SCORES.items()})
        row["Training Time (s)"] = elapsed
        rows.append(row)
        predictions[key] = test_prediction

    return rows, predictions


def summarize(metrics):
    # 先算各年误差，再让五个年份各占五分之一；不同于把所有小时混在一起算 RMSE。
    test_columns = [f"Test {name}" for name in SCORES.values()]
    # Each model contributes one score per year. pandas std uses sample SD (ddof=1).
    summary = (
        metrics.melt(id_vars="Model", value_vars=test_columns, var_name="Metric")
        .groupby(["Model", "Metric"], sort=False)["value"]
        .agg(Mean="mean", **{"Standard Deviation": "std"}, Minimum="min", Maximum="max")
        .reset_index()
    )
    summary["Aggregation"] = "Five equally weighted test years (sample SD, ddof=1)"
    return summary


def plot_results(metrics, summary, out):
    for name, filename in (("RMSE", "rmse"), ("R²", "r2")):
        metric = f"Test {name}"
        figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for label, group in metrics.groupby("Model", sort=False):
            ax.plot(group["Test Year"], group[metric], marker="o", label=label)
        ax.set(title=f"{metric} by Year and Model", xlabel="Test Year", ylabel=metric, xticks=YEARS)
        ax.legend(title="Model")
        figure.savefig(out / f"test_{filename}_by_year.png", dpi=160)
        plt.close(figure)

        scores = summary.loc[summary["Metric"] == metric]
        figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.errorbar(scores["Model"], scores["Mean"], yerr=scores["Standard Deviation"], fmt="o", capsize=6)
        ax.set(title=f"Mean {metric} with Standard Deviation", xlabel="Model",
               ylabel=f"{metric} (Equal-Year Mean ± 1 Sample SD)")
        figure.savefig(out / f"mean_test_{filename}.png", dpi=160)
        plt.close(figure)


def main():
    out = ROOT / "runs/keras/leave-one-year-out"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choices = json.loads((ROOT / "configs/fixed_models.json").read_text())
    data = load_years(ROOT, YEARS)
    rows = []
    predictions = []
    for year in YEARS:
        year_rows, year_predictions = evaluate_year(data, year, choices)
        rows.extend(year_rows)
        predictions.append(year_predictions)

    metrics = pd.DataFrame(rows)
    summary = summarize(metrics)
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    plot_results(metrics, summary, out)

    print("\nLeave-One-Year-Out Results")
    print(metrics.to_string(index=False, float_format="{:.6f}".format))
    print("\nFive Equally Weighted Test Years (Sample SD, ddof=1)")
    print(summary.drop(columns="Aggregation").to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
