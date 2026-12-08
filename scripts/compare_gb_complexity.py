"""Compare Gradient Boosting tree depths across full-year holdouts."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2011, 2012, 2013, 2014, 2015)
DEPTHS = (1, 2, 3, 4, 5, 6)
SEEDS = (276, 277, 278)
BASELINE = (3, 276)
FOLD_KEYS = ["Max Depth", "Seed", "Test Year"]
ROW_KEYS = ["row_id", "year", TARGET]
SCORES = {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}


def prediction_column(depth, seed):
    return f"depth={depth}_seed={seed}"


def load_baseline(data):
    source = ROOT / "runs/keras/leave-one-year-out"
    metrics = pd.read_csv(source / "metrics.csv", float_precision="round_trip")
    metrics = metrics.loc[metrics["Model"].eq("Gradient Boosting")].drop(columns="Model").copy()
    predictions = pd.read_csv(source / "predictions.csv", usecols=[*ROW_KEYS, "gradient_boosting"],
                              float_precision="round_trip")
    pd.testing.assert_frame_equal(predictions[ROW_KEYS], data[ROW_KEYS], atol=1e-12, rtol=0)
    if tuple(metrics["Test Year"]) != YEARS:
        raise ValueError("Gradient Boosting baseline must contain one fold per year")
    for row in metrics.to_dict("records"):
        fold = predictions.loc[predictions["year"].eq(row["Test Year"])]
        actual, predicted = fold[TARGET], fold["gradient_boosting"]
        if (row["Testing Samples"], row["Training Samples"]) != (len(fold), len(data) - len(fold)):
            raise ValueError(f"Baseline sample counts do not match for {row['Test Year']}")
        scores = regression_metrics(actual, predicted)
        np.testing.assert_allclose([row[f"Test {name}"] for name in SCORES.values()],
                                   [scores[key] for key in SCORES], atol=1e-10, rtol=0)
        metrics.loc[metrics["Test Year"].eq(row["Test Year"]), "Mean Prediction Bias"] = (predicted - actual).mean()
    metrics["Generalization Gap"] = metrics["Test RMSE"] - metrics["Train RMSE"]
    metrics["Max Depth"], metrics["Seed"] = BASELINE
    metrics["Source"] = "Reused leave-one-year-out baseline"
    return metrics, predictions["gradient_boosting"]


def evaluate_pair(data, choice, depth, seed):
    params = {**choice["params"], "max_depth": depth}
    rows, predictions = [], []
    with threadpool_limits(limits=1):
        for year in YEARS:
            is_test = data["year"].eq(year)
            train, test = data.loc[~is_test], data.loc[is_test]
            x_train, y_train = train[FEATURES], train[TARGET]
            x_test, y_test = test[FEATURES], test[TARGET]
            model = build_model(choice["model"], params, seed)
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

            row = {"Max Depth": depth, "Seed": seed, "Test Year": year,
                   "Training Samples": len(train), "Testing Samples": len(test)}
            for split, actual, predicted in (
                ("Train", y_train, train_prediction), ("Test", y_test, test_prediction),
            ):
                scores = regression_metrics(actual, predicted)
                row.update({f"{split} {name}": scores[key] for key, name in SCORES.items()})
            row["Training Time (s)"] = elapsed
            row["Generalization Gap"] = row["Test RMSE"] - row["Train RMSE"]
            row["Mean Prediction Bias"] = (test_prediction - y_test).mean()
            row["Source"] = "New fit"
            rows.append(row)
            predictions.append(pd.Series(test_prediction, index=test.index))
    return pd.DataFrame(rows), pd.concat(predictions)


def summarize(metrics):
    mean_columns = ["Train RMSE", "Test RMSE", "Test MAE", "Test R²", "Generalization Gap"]
    summary = metrics.groupby("Max Depth")[mean_columns].mean().add_prefix("Mean ")
    yearly = metrics.groupby(["Max Depth", "Test Year"])[["Test RMSE", "Test R²"]].mean()
    for name, reduce, worst_year in (("RMSE", "max", "idxmax"), ("R²", "min", "idxmin")):
        by_depth = yearly[f"Test {name}"].unstack("Test Year")
        summary[f"Worst-year {name}"] = by_depth.agg(reduce, axis=1)
        summary[f"Worst Year for {name}"] = by_depth.agg(worst_year, axis=1)
    by_seed = metrics.groupby(["Max Depth", "Seed"])["Test RMSE"].mean()
    summary["Seed RMSE Standard Deviation"] = by_seed.groupby("Max Depth").std(ddof=1)
    summary["RMSE Rank"] = summary["Mean Test RMSE"].rank(method="min").astype(int)
    return summary, yearly["Test RMSE"].unstack("Test Year")


def plot_results(summary, yearly, out):
    for title, columns, ylabel, filename in (
        ("Train/Test RMSE vs Tree Depth", ["Mean Train RMSE", "Mean Test RMSE"],
         "Mean RMSE", "train_test_rmse_by_depth.png"),
        ("Mean Test R² vs Tree Depth", ["Mean Test R²"],
         "Mean Test R²", "mean_test_r2_by_depth.png"),
        ("Generalization Gap vs Tree Depth", ["Mean Generalization Gap"],
         "Mean Test RMSE − Train RMSE", "generalization_gap_by_depth.png"),
    ):
        figure, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for column in columns:
            ax.plot(summary.index, summary[column], marker="o", label=column)
        if len(columns) > 1:
            ax.legend()
        ax.axvline(BASELINE[0], color="gray", alpha=0.45, linestyle="--")
        ax.set(title=title, xlabel="Maximum Tree Depth", ylabel=ylabel, xticks=DEPTHS)
        ax.grid(axis="y", alpha=0.25)
        figure.savefig(out / filename, dpi=160)
        plt.close(figure)

    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    image = ax.imshow(yearly, aspect="auto", cmap="viridis_r")
    ax.set(title="Test RMSE by Year and Tree Depth", xlabel="Held-out Year", ylabel="Maximum Tree Depth",
           xticks=range(len(YEARS)), xticklabels=YEARS, yticks=range(len(DEPTHS)), yticklabels=DEPTHS)
    for (row, column), value in np.ndenumerate(yearly.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if image.norm(value) > 0.52 else "black")
    figure.colorbar(image, ax=ax, label="Test RMSE (Mean Across Seeds)")
    figure.savefig(out / "test_rmse_by_year_and_depth.png", dpi=160)
    plt.close(figure)


def main():
    out = ROOT / "runs/keras/gb-complexity-loyo"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["gradient_boosting"]
    expected_params = {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.05,
                       "min_samples_leaf": 1, "subsample": 1.0}
    if choice["model"] != "gradient_boosting" or choice["features"] != FEATURES:
        raise ValueError("Model or features do not match the Gradient Boosting baseline")
    effective_params = build_model(choice["model"], choice["params"], BASELINE[1]).get_params()
    if any(effective_params[key] != value for key, value in expected_params.items()):
        raise ValueError("Fixed parameters do not match the Gradient Boosting baseline")

    data = load_years(ROOT, YEARS)
    baseline_rows, baseline_pred = load_baseline(data)
    rows = [baseline_rows]
    columns = {prediction_column(*BASELINE): baseline_pred}
    print("Verified five existing Gradient Boosting baseline folds", flush=True)

    pairs = [(depth, seed) for depth in DEPTHS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=8) as executor:
        jobs = {executor.submit(evaluate_pair, data, choice, depth, seed): (depth, seed)
                for depth, seed in pairs if (depth, seed) != BASELINE}
        for count, job in enumerate(as_completed(jobs), start=1):
            depth, seed = jobs[job]
            pair_rows, pair_predictions = job.result()
            rows.append(pair_rows)
            columns[prediction_column(depth, seed)] = pair_predictions
            print(f"Completed {count}/{len(jobs)}: depth={depth}, seed={seed}", flush=True)

    metrics = pd.concat(rows, ignore_index=True).set_index(FOLD_KEYS).sort_index()
    expected = pd.MultiIndex.from_product([DEPTHS, SEEDS, YEARS], names=FOLD_KEYS)
    pd.testing.assert_index_equal(metrics.index, expected)
    metrics = metrics.reset_index()
    prediction_columns = [prediction_column(*pair) for pair in pairs]
    predictions = data[ROW_KEYS].join(pd.DataFrame(columns)[prediction_columns])
    summary, yearly = summarize(metrics)
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv")
    predictions.to_csv(out / "predictions.csv", index=False)
    plot_results(summary, yearly, out)

    fmt = "{:.6f}".format
    print("\nEqual-Year and Equal-Seed Summary (Sample Seed SD, ddof=1)")
    print(summary.to_string(float_format=fmt))
    print("\nTest RMSE by Held-out Year (Mean Across Seeds)")
    print(yearly.to_string(float_format=fmt))
    print(f"\nLowest mean Test RMSE at depth {summary['Mean Test RMSE'].idxmin()}")


if __name__ == "__main__":
    main()
