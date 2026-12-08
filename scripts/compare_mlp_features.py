"""Run single-feature MLP ablations on the existing full-year holdouts."""

import json
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_mlp_architectures import ROOT, SCORES, SEED, YEARS, plt, summarize
from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

BASELINE = "All Features"
LAYERS = (8,)
ABLATIONS = {f"Drop {feature}": [name for name in FEATURES if name != feature]
             for feature in FEATURES}


def load_baseline(data):
    source = ROOT / "runs/keras/mlp-architecture-loyo"
    metrics = pd.read_csv(source / "metrics.csv")
    metrics = metrics.loc[metrics["Architecture"].eq(str(LAYERS))].drop(columns="Architecture")
    metrics.insert(1, "Feature Set", BASELINE)
    predictions = pd.read_csv(source / "predictions.csv", usecols=["row_id", "year", TARGET, str(LAYERS)])
    predictions = predictions.rename(columns={str(LAYERS): BASELINE})
    pd.testing.assert_frame_equal(predictions[["row_id", "year", TARGET]], data[["row_id", "year", TARGET]])
    if tuple(metrics["Test Year"]) != YEARS:
        raise ValueError("Baseline must contain one result per held-out year in order")
    for row in metrics.to_dict("records"):
        fold = predictions.loc[predictions["year"].eq(row["Test Year"])]
        if (row["Testing Samples"], row["Training Samples"]) != (len(fold), len(data) - len(fold)):
            raise ValueError(f"Baseline fold sizes do not match for {row['Test Year']}")
        scores = regression_metrics(fold[TARGET], fold[BASELINE])
        np.testing.assert_allclose([row[f"Test {name}"] for name in SCORES.values()],
                                   [scores[key] for key in SCORES], atol=1e-10, rtol=0)
    return metrics, predictions


def evaluate_year(data, year, model_name, params):
    train = data.loc[data["year"].ne(year)]
    test = data.loc[data["year"].eq(year)]
    y_train, y_test = train[TARGET], test[TARGET]
    rows, predictions = [], {}
    for label, features in ABLATIONS.items():
        print(f"Test year {year}: {label}", flush=True)
        model = build_model(model_name, params, SEED)
        x_train, x_test = train[features], test[features]
        with threadpool_limits(limits=1):
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

        row = {"Test Year": year, "Feature Set": label,
               "Training Samples": len(train), "Testing Samples": len(test)}
        for split, actual, predicted in (
            ("Train", y_train, train_prediction), ("Test", y_test, test_prediction),
        ):
            scores = regression_metrics(actual, predicted)
            row.update({f"{split} {name}": scores[key] for key, name in SCORES.items()})
        row["Training Time (s)"] = elapsed
        row["Iterations"] = model.regressor_.named_steps["model"].n_iter_
        row["Generalization Gap"] = row["Test RMSE"] - row["Train RMSE"]
        row["Mean Prediction Bias"] = (test_prediction - y_test).mean()
        rows.append(row)
        predictions[label] = test_prediction
    return rows, pd.DataFrame(predictions, index=test.index)


def plot_results(deltas, summary, out):
    figure, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    scale = deltas.abs().to_numpy().max()
    image = ax.imshow(deltas, aspect="auto", cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set(title="Test RMSE Change by Held-out Year", xlabel="Test Year", ylabel="Feature Removed",
           xticks=range(len(YEARS)), xticklabels=YEARS,
           yticks=range(len(deltas)), yticklabels=FEATURES)
    for (row, column), value in np.ndenumerate(deltas.to_numpy()):
        ax.text(column, row, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 * scale else "black")
    figure.colorbar(image, ax=ax, label="Test RMSE Change vs. All Features")
    figure.savefig(out / "test_rmse_change_by_year.png", dpi=160)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.errorbar(summary["Mean Test RMSE"], summary["Feature Set"],
                xerr=summary["SD Test RMSE"], fmt="o", capsize=4)
    ax.axvline(summary.loc[0, "Mean Test RMSE"], linestyle="--", color="gray", label="All Features Mean")
    ax.set(title="Mean Test RMSE by Feature Set", xlabel="Test RMSE (Equal-Year Mean ± 1 Sample SD)",
           ylabel="Feature Set")
    ax.invert_yaxis()
    ax.legend()
    figure.savefig(out / "mean_test_rmse.png", dpi=160)
    plt.close(figure)


def main():
    out = ROOT / "runs/keras/mlp-feature-selection-loyo"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]
    params = {**choice["params"], "hidden_layer_sizes": LAYERS}
    if (choice["model"], choice["features"], params) != (
        "mlp", FEATURES, {"hidden_layer_sizes": LAYERS, "alpha": 0.01, "learning_rate_init": 0.001},
    ):
        raise ValueError("Fixed MLP settings do not match the architecture baseline")
    data = load_years(ROOT, YEARS)
    baseline, predictions = load_baseline(data)
    print("Verified and loaded five existing all-feature MLP (8,) folds", flush=True)

    rows, frames = [], []
    for year in YEARS:
        fold_rows, fold_predictions = evaluate_year(data, year, choice["model"], params)
        rows.extend(fold_rows)
        frames.append(fold_predictions)
    metrics = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
    predictions = predictions.join(pd.concat(frames))
    summary = summarize(metrics.rename(columns={"Feature Set": "Architecture"}), predictions)
    summary = summary.rename(columns={"Architecture": "Feature Set"})
    baseline_mean = summary.loc[0, "Mean Test RMSE"]
    summary["Mean RMSE Change vs Baseline"] = summary["Mean Test RMSE"] - baseline_mean
    summary["Mean RMSE Change vs Baseline (%)"] = 100 * summary["Mean RMSE Change vs Baseline"] / baseline_mean
    yearly = metrics.pivot(index="Feature Set", columns="Test Year", values="Test RMSE")
    deltas = yearly.loc[list(ABLATIONS)].sub(yearly.loc[BASELINE], axis="columns")

    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    plot_results(deltas, summary, out)

    fmt = "{:.6f}".format
    for name in SCORES.values():
        metric = f"Test {name}"
        table = metrics.pivot(index="Feature Set", columns="Test Year", values=metric)
        print(f"\n{metric} by Held-out Year")
        print(table.reindex([BASELINE, *ABLATIONS]).to_string(float_format=fmt))
    print("\nTest RMSE Change vs. All Features (negative means improvement)")
    print(deltas.to_string(float_format=fmt))
    print("\nEqual-Year Summary (Sample SD, ddof=1) and Pooled Out-of-Fold Metrics")
    print(summary.drop(columns="Yearly Aggregation").to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
