"""Compare fixed MLP architectures on five full-year holdouts."""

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
ARCHITECTURES = ((8,), (16,), (32,), (64,), (64, 32))
SEED = 276
SCORES = {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}


def evaluate_year(data, year, choice):
    train = data.loc[data["year"] != year]
    test = data.loc[data["year"] == year]
    x_train, y_train = train[FEATURES], train[TARGET]
    x_test, y_test = test[FEATURES], test[TARGET]
    predictions = test[["row_id", "year", TARGET]].copy()
    rows = []

    for layers in ARCHITECTURES:
        params = {**choice["params"], "hidden_layer_sizes": layers}
        model = build_model(choice["model"], params, SEED)
        print(f"Test year {year}: training MLP {layers}", flush=True)
        with threadpool_limits(limits=1):
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

        row = {"Test Year": year, "Architecture": str(layers),
               "Training Samples": len(train), "Testing Samples": len(test)}
        for split, actual, predicted in (
            ("Train", y_train, train_prediction), ("Test", y_test, test_prediction),
        ):
            scores = regression_metrics(actual, predicted)
            row.update({f"{split} {name}": scores[metric] for metric, name in SCORES.items()})
        row["Training Time (s)"] = elapsed
        row["Iterations"] = model.regressor_.named_steps["model"].n_iter_
        row["Generalization Gap"] = row["Test RMSE"] - row["Train RMSE"]
        row["Mean Prediction Bias"] = (test_prediction - y_test).mean()
        rows.append(row)
        predictions[str(layers)] = test_prediction
    return rows, predictions


def summarize(metrics, predictions):
    rows = []
    for architecture, group in metrics.groupby("Architecture", sort=False):
        pooled = regression_metrics(predictions[TARGET], predictions[architecture])
        group = group.set_index("Test Year")
        row = {"Architecture": architecture}
        for metric, name in SCORES.items():
            yearly = group[f"Test {name}"]
            row[f"Mean Test {name}"] = yearly.mean()
            row[f"SD Test {name}"] = yearly.std(ddof=1)
            row[f"Pooled OOF {name}"] = pooled[metric]
        for name, worst_year in (("RMSE", group["Test RMSE"].idxmax()),
                                 ("R²", group["Test R²"].idxmin())):
            row[f"Worst-case {name}"] = group.loc[worst_year, f"Test {name}"]
            row[f"Worst-case {name} Year"] = worst_year
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["Yearly Aggregation"] = "Five equally weighted test years (sample SD, ddof=1)"
    return summary


def plot_results(metrics, summary, out):
    for plot_means, filename in ((False, "test_metrics_by_year.png"), (True, "mean_test_metrics.png")):
        figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for ax, name in zip(axes, SCORES.values()):
            metric = f"Test {name}"
            if plot_means:
                ax.errorbar(summary["Architecture"], summary[f"Mean {metric}"],
                            yerr=summary[f"SD {metric}"], fmt="o", capsize=5)
                ax.set(title=f"Mean {metric}", xlabel="Hidden Layer Sizes",
                       ylabel=f"{metric} (Mean ± 1 Sample SD)")
            else:
                for architecture, group in metrics.groupby("Architecture", sort=False):
                    ax.plot(group["Test Year"], group[metric], marker="o", label=architecture)
                ax.set(title=metric, xlabel="Test Year", ylabel=metric, xticks=YEARS)
        if not plot_means:
            axes[-1].legend(title="Hidden Layer Sizes")
        figure.suptitle("MLP Test Metrics: Five Equally Weighted Years" if plot_means
                        else "MLP Test Metrics by Held-out Year")
        figure.savefig(out / filename, dpi=160)
        plt.close(figure)


def main():
    out = ROOT / "runs/keras/mlp-architecture-loyo"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]
    data = load_years(ROOT, YEARS)
    rows, prediction_frames = [], []
    for year in YEARS:
        fold_rows, fold_predictions = evaluate_year(data, year, choice)
        rows.extend(fold_rows)
        prediction_frames.append(fold_predictions)

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = summarize(metrics, predictions)
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    plot_results(metrics, summary, out)

    print("\nMLP Architecture Results by Held-out Year")
    print(metrics.to_string(index=False, float_format="{:.6f}".format))
    print("\nEqual-Year Summary (Sample SD, ddof=1) and Pooled Out-of-Fold Metrics")
    print(summary.drop(columns="Yearly Aggregation").to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
