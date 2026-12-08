"""Extend the MLP L2 grid and combine its results with the completed search."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from compare_mlp_regularization import (
    ALPHAS, FEATURES, ROOT, ROW_KEYS, SCORES, SEEDS, TARGET, TEST_METRICS, YEARS,
    evaluate_pair, plt, prediction_column, regression_metrics, summarize, load_years,
)

NEW_ALPHAS = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
FOLD_KEYS = ["Alpha", "Seed", "Test Year"]
DISPLAY_COLUMNS = [
    "Alpha", "Mean Train RMSE", "Mean Test RMSE", "Mean Test MAE", "Mean Test R²",
    "Worst-year Test RMSE", "Worst Year for Test RMSE", "Worst-year Test R²",
    "Worst Year for Test R²", "Seed SD Test RMSE",
]


def load_previous_results(data):
    previous = ROOT / "runs/keras/mlp-regularization-loyo"
    metrics = pd.read_csv(previous / "metrics.csv", float_precision="round_trip")
    predictions = pd.read_csv(previous / "predictions.csv", float_precision="round_trip")
    expected = pd.MultiIndex.from_product([ALPHAS, SEEDS, YEARS], names=FOLD_KEYS)
    pd.testing.assert_index_equal(metrics.set_index(FOLD_KEYS).sort_index().index, expected)
    pd.testing.assert_frame_equal(predictions[ROW_KEYS], data[ROW_KEYS], atol=1e-12, rtol=0)
    expected_columns = [prediction_column(alpha, seed) for alpha in ALPHAS for seed in SEEDS]
    if list(predictions.columns) != [*ROW_KEYS, *expected_columns]:
        raise ValueError("Previous predictions do not cover the original alpha and seed grid")

    for year, group in metrics.groupby("Test Year"):
        fold = predictions.loc[predictions["year"].eq(year)]
        if not (group["Testing Samples"].eq(len(fold)).all()
                and group["Training Samples"].eq(len(data) - len(fold)).all()):
            raise ValueError(f"Previous fold sizes do not match for {year}")
        for row in group.to_dict("records"):
            actual = fold[TARGET]
            predicted = fold[prediction_column(row["Alpha"], row["Seed"])]
            scores = regression_metrics(actual, predicted)
            np.testing.assert_allclose([row[metric] for metric in TEST_METRICS],
                                       [scores[key] for key in SCORES], atol=1e-10, rtol=0)

    summary, seeds, _ = summarize(metrics, predictions)
    for name, recalculated in (("summary.csv", summary), ("seed_summary.csv", seeds)):
        saved = pd.read_csv(previous / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(recalculated, saved, atol=1e-10, rtol=0)
    return metrics, predictions


def plot_curves(summary, out):
    ticks = [0, 0.0001, 0.001, 0.01, 0.1, 1, 10]
    for title, ylabel, columns, filename in (
        ("Train and Test RMSE vs Alpha", "Mean RMSE", ("Train RMSE", "Test RMSE"),
         "train_and_test_rmse.png"),
        ("Mean Test R² vs Alpha", "Mean Test R²", ("Test R²",), "mean_test_r2.png"),
    ):
        figure, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for metric in columns:
            ax.plot(summary["Alpha"], summary[f"Mean {metric}"], marker="o", label=metric)
        ax.set_xscale("symlog", linthresh=0.0001)
        ax.set(title=title, xlabel="Alpha (Symmetric Log Scale)", ylabel=ylabel,
               xticks=ticks, xticklabels=[f"{tick:g}" for tick in ticks])
        ax.grid(axis="y", alpha=0.25)
        if len(columns) > 1:
            ax.legend()
        figure.savefig(out / filename, dpi=160)
        plt.close(figure)


def main():
    out = ROOT / "runs/keras/mlp-regularization-extended-loyo"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]
    params = {**choice["params"], "hidden_layer_sizes": (8,)}
    if (choice["model"], choice["features"], params) != (
        "mlp", FEATURES, {"hidden_layer_sizes": (8,), "alpha": 0.01, "learning_rate_init": 0.001},
    ):
        raise ValueError("Fixed MLP settings do not match the original regularization search")
    data = load_years(ROOT, YEARS)
    old_metrics, old_predictions = load_previous_results(data)
    print(f"Verified {len(old_metrics)} existing folds and their predictions and summaries", flush=True)

    pairs = [(alpha, seed) for alpha in NEW_ALPHAS for seed in SEEDS]
    rows, columns = [], {}
    with ProcessPoolExecutor(max_workers=8) as executor:
        jobs = {executor.submit(evaluate_pair, data, choice["model"], params, alpha, seed): (alpha, seed)
                for alpha, seed in pairs}
        for count, job in enumerate(as_completed(jobs), start=1):
            alpha, seed = jobs[job]
            pair_rows, pair_predictions = job.result()
            rows.append(pair_rows)
            columns[prediction_column(alpha, seed)] = pair_predictions
            print(f"Completed {count}/{len(jobs)}: alpha={alpha:g}, seed={seed}", flush=True)

    new_metrics = pd.concat(rows, ignore_index=True).sort_values(FOLD_KEYS)
    ordered_columns = [prediction_column(*pair) for pair in pairs]
    new_predictions = pd.DataFrame(columns)[ordered_columns]
    combined_metrics = pd.concat([old_metrics, new_metrics], ignore_index=True)
    combined_predictions = old_predictions.join(new_predictions)
    summary, seeds, years = summarize(combined_metrics, combined_predictions)
    out.mkdir(parents=True, exist_ok=False)
    new_metrics.to_csv(out / "new_metrics.csv", index=False)
    data[ROW_KEYS].join(new_predictions).to_csv(out / "new_predictions.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    seeds.to_csv(out / "seed_summary.csv", index=False)
    years.to_csv(out / "yearly_test_rmse.csv")
    plot_curves(summary, out)

    print("\nEqual-Year and Equal-Seed Summary (Sample SD, ddof=1)")
    print(summary[DISPLAY_COLUMNS].to_string(index=False, float_format="{:.6f}".format))
    best = summary.loc[summary["Mean Test RMSE"].idxmin()]
    print(f"\nLowest mean Test RMSE: {best['Mean Test RMSE']:.6f} (alpha={best['Alpha']:g})")


if __name__ == "__main__":
    main()
