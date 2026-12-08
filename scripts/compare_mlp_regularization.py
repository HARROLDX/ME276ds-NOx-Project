"""Compare MLP L2 penalties across five held-out years and three seeds."""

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
ALPHAS = (0, 0.0001, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.05, 0.1)
SEEDS = (276, 277, 278)
BASELINE = (0.01, 276)
INPUTS = [feature for feature in FEATURES if feature != "AFDP"]
SCORES = {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}
TRAIN_METRICS = [f"Train {name}" for name in SCORES.values()]
TEST_METRICS = [f"Test {name}" for name in SCORES.values()]
ROW_KEYS = ["row_id", "year", TARGET]


def prediction_column(alpha, seed):
    return f"alpha={alpha:g}_seed={seed}"


def load_baseline(data):
    source = ROOT / "runs/keras/mlp-feature-selection-loyo"
    rows = pd.read_csv(source / "metrics.csv", float_precision="round_trip")
    rows = rows.loc[rows["Feature Set"].eq("Drop AFDP")].drop(columns="Feature Set")
    pred = pd.read_csv(source / "predictions.csv", usecols=[*ROW_KEYS, "Drop AFDP"],
                       float_precision="round_trip")
    pd.testing.assert_frame_equal(pred[ROW_KEYS], data[ROW_KEYS], atol=1e-12, rtol=0)
    if tuple(rows["Test Year"]) != YEARS:
        raise ValueError("Drop AFDP baseline must contain all five test years")
    for row in rows.to_dict("records"):
        fold = pred.loc[pred["year"].eq(row["Test Year"])]
        actual, predicted = fold[TARGET], fold["Drop AFDP"]
        if (row["Testing Samples"], row["Training Samples"]) != (len(fold), len(data) - len(fold)):
            raise ValueError(f"Baseline fold sizes do not match for {row['Test Year']}")
        scores = regression_metrics(actual, predicted)
        np.testing.assert_allclose([row[f"Test {name}"] for name in SCORES.values()],
                                   [scores[key] for key in SCORES], atol=1e-10, rtol=0)
        np.testing.assert_allclose(row["Mean Prediction Bias"], (predicted - actual).mean(), atol=1e-10, rtol=0)
        np.testing.assert_allclose(row["Generalization Gap"], row["Test RMSE"] - row["Train RMSE"],
                                   atol=1e-10, rtol=0)
    rows.insert(0, "Seed", BASELINE[1])
    rows.insert(0, "Alpha", BASELINE[0])
    rows["Source"] = "Reused Drop AFDP baseline"
    return rows, pred["Drop AFDP"]


def evaluate_pair(data, model_name, params, alpha, seed):
    rows, predictions = [], []
    with threadpool_limits(limits=1):
        for year in YEARS:
            is_test = data["year"].eq(year)
            train, test = data.loc[~is_test], data.loc[is_test]
            x_train, y_train = train[INPUTS], train[TARGET]
            x_test, y_test = test[INPUTS], test[TARGET]
            model = build_model(model_name, {**params, "alpha": alpha}, seed)
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

            row = {"Alpha": alpha, "Seed": seed, "Test Year": year,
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
            row["Source"] = "New fit"
            rows.append(row)
            predictions.append(pd.Series(test_prediction, index=test.index))
    return pd.DataFrame(rows), pd.concat(predictions)


def summarize(metrics, predictions):
    seed_rows = []
    for (alpha, seed), group in metrics.groupby(["Alpha", "Seed"]):
        row = {"Alpha": alpha, "Seed": seed}
        pooled = regression_metrics(predictions[TARGET], predictions[prediction_column(alpha, seed)])
        row.update({f"Mean {metric}": group[metric].mean() for metric in TRAIN_METRICS + TEST_METRICS})
        row.update({f"Pooled OOF {name}": pooled[key] for key, name in SCORES.items()})
        seed_rows.append(row)
    seed_summary = pd.DataFrame(seed_rows)
    by_year = metrics.groupby(["Alpha", "Test Year"])[TEST_METRICS].mean()
    rows = []
    for alpha, group in seed_summary.groupby("Alpha"):
        yearly = by_year.loc[alpha]
        row = {"Alpha": alpha}
        row.update({f"Mean {metric}": group[f"Mean {metric}"].mean()
                    for metric in TRAIN_METRICS + TEST_METRICS})
        for metric in TEST_METRICS:
            row[f"Year SD {metric}"] = yearly[metric].std(ddof=1)
            row[f"Seed SD {metric}"] = group[f"Mean {metric}"].std(ddof=1)
            row[f"Seed Range {metric}"] = group[f"Mean {metric}"].max() - group[f"Mean {metric}"].min()
        for metric, year in (("Test RMSE", yearly["Test RMSE"].idxmax()),
                             ("Test MAE", yearly["Test MAE"].idxmax()),
                             ("Test R²", yearly["Test R²"].idxmin())):
            row[f"Worst-year {metric}"] = yearly.loc[year, metric]
            row[f"Worst Year for {metric}"] = year
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["RMSE Rank"] = summary["Mean Test RMSE"].rank(method="min").astype(int)
    summary["Aggregation"] = "Equal weight per year and seed; year SD across seed means; seed SD across year means; sample SD"
    seed_summary["Aggregation"] = "Equal-year means; pooled OOF across individual held-out rows"
    return summary, seed_summary, by_year["Test RMSE"].unstack("Test Year")


def plot_results(summary, seeds, years, out):
    ticks = [f"{alpha:g}" for alpha in ALPHAS]
    x = range(len(ALPHAS))
    for metric, filename in (("Test RMSE", "mean_test_rmse"), ("Test R²", "mean_test_r2"),
                             ("Train and Test RMSE", "train_and_test_rmse"),
                             ("Seed", "performance_by_seed")):
        figure, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        if metric == "Seed":
            for seed, group in seeds.groupby("Seed"):
                ax.plot(x, group["Mean Test RMSE"], marker="o", label=f"Seed {seed}")
            title, ylabel = "Regularization Performance by Random Seed", "Mean Test RMSE (Equal-Year)"
            ax.legend()
        elif metric == "Train and Test RMSE":
            for split in ("Train", "Test"):
                ax.plot(x, summary[f"Mean {split} RMSE"], marker="o", label=split)
            title, ylabel = "Train and Test RMSE vs Alpha", "Mean RMSE (Equal-Year and Equal-Seed)"
            ax.legend()
        else:
            ax.errorbar(x, summary[f"Mean {metric}"], yerr=summary[f"Year SD {metric}"],
                        marker="o", capsize=4, label="Mean ± 1 Year SD")
            title, ylabel = f"Mean {metric} vs Alpha", metric
            ax.legend()
        ax.set(title=title, xlabel="Alpha (Tested Values)", ylabel=ylabel, xticks=x, xticklabels=ticks)
        figure.savefig(out / f"{filename}.png", dpi=160)
        plt.close(figure)

    figure, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    image = ax.imshow(years, aspect="auto", cmap="viridis_r")
    ax.set(title="Test RMSE by Year and Alpha", xlabel="Held-out Year", ylabel="Alpha",
           xticks=range(len(YEARS)), xticklabels=YEARS, yticks=x, yticklabels=ticks)
    for (row, col), value in np.ndenumerate(years.to_numpy()):
        ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                color="white" if image.norm(value) > 0.52 else "black")
    figure.colorbar(image, ax=ax, label="Test RMSE (Mean Across Seeds)")
    figure.savefig(out / "test_rmse_by_year_and_alpha.png", dpi=160)
    plt.close(figure)


def main():
    out = ROOT / "runs/keras/mlp-regularization-loyo"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]
    params = {**choice["params"], "hidden_layer_sizes": (8,)}
    if (choice["model"], choice["features"], params) != (
        "mlp", FEATURES, {"hidden_layer_sizes": (8,), "alpha": 0.01, "learning_rate_init": 0.001},
    ):
        raise ValueError("Fixed MLP settings do not match the Drop AFDP baseline")
    data = load_years(ROOT, YEARS)
    baseline_rows, baseline_pred = load_baseline(data)
    rows = [baseline_rows]
    columns = {prediction_column(*BASELINE): baseline_pred}
    print("Verified five existing Drop AFDP baseline folds", flush=True)

    pairs = [(alpha, seed) for alpha in ALPHAS for seed in SEEDS]
    # Separate processes allow independent fits to run concurrently, each with one numerical thread.
    with ProcessPoolExecutor(max_workers=8) as executor:
        jobs = {executor.submit(evaluate_pair, data, choice["model"], params, alpha, seed): (alpha, seed)
                for alpha, seed in pairs if (alpha, seed) != BASELINE}
        for count, job in enumerate(as_completed(jobs), start=1):
            alpha, seed = jobs[job]
            pair_rows, pair_pred = job.result()
            rows.append(pair_rows)
            columns[prediction_column(alpha, seed)] = pair_pred
            print(f"Completed {count}/{len(jobs)}: alpha={alpha:g}, seed={seed}", flush=True)

    metrics = pd.concat(rows, ignore_index=True).sort_values(["Alpha", "Seed", "Test Year"])
    predictions = data[ROW_KEYS].join(pd.DataFrame({prediction_column(*pair): columns[prediction_column(*pair)]
                                                   for pair in pairs}))
    summary, seeds, years = summarize(metrics, predictions)
    out.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    seeds.to_csv(out / "seed_summary.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)
    plot_results(summary, seeds, years, out)
    print("\nTest RMSE by Year and Alpha (Mean Across Seeds)")
    print(years.to_string(float_format="{:.6f}".format))
    print("\nEqual-Year and Equal-Seed Summary (Sample SD, ddof=1)")
    print(summary.drop(columns="Aggregation").sort_values("RMSE Rank").to_string(index=False, float_format="{:.6f}".format))
    print("\nPer-Seed Summary and Pooled OOF Scores")
    print(seeds.drop(columns="Aggregation").to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
