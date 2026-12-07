"""Compare four sequential MLP configurations on the same seeds and years."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from compare_mlp_regularization import ROOT, ROW_KEYS, SCORES, SEEDS, YEARS, plt, prediction_column
from nox_project.data import FEATURES, TARGET, load_years
from nox_project.metrics import regression_metrics
from nox_project.models import build_model

# 同一组年份与种子比较四步配置。最后一档 alpha=0.5 来自跨年筛选。
STAGES = {
    1: ("Initial MLP", (32,), FEATURES, 0.01),
    2: ("Architecture Selection", (8,), FEATURES, 0.01),
    3: ("Feature Selection", (8,), [name for name in FEATURES if name != "AFDP"], 0.01),
    4: ("L2 Regularization", (8,), [name for name in FEATURES if name != "AFDP"], 0.5),
}
FOLD_KEYS = ["Stage", "Seed", "Test Year"]
MEANS = ["Train RMSE", "Test RMSE", "Test MAE", "Test R²", "Generalization Gap"]


def stage_settings(stage):
    name, layers, features, alpha = STAGES[stage]
    # 每层参数数目＝(上一层宽度＋一个偏置项)×本层宽度。
    widths = (len(features), *layers, 1)
    return {
        "Stage": stage, "Configuration": name, "Hidden Layers": str(layers),
        "Input Features": ", ".join(features), "Alpha": alpha,
        "Trainable Parameters": sum((n_in + 1) * n_out for n_in, n_out in zip(widths, widths[1:])),
    }


def verify_reused(rows, predictions, data, stage, seeds):
    # 复用归档前核对年份、种子、行标识，再用逐行预测复算折指标。
    expected = pd.MultiIndex.from_product([seeds, YEARS], names=["Seed", "Test Year"])
    pd.testing.assert_index_equal(rows.set_index(["Seed", "Test Year"]).sort_index().index, expected)
    pd.testing.assert_frame_equal(predictions[ROW_KEYS], data[ROW_KEYS], atol=1e-12, rtol=0)
    alpha = STAGES[stage][3]
    for row in rows.to_dict("records"):
        fold = predictions.loc[predictions["year"].eq(row["Test Year"])]
        actual = fold[TARGET]
        predicted = fold[prediction_column(alpha, row["Seed"])]
        if (row["Testing Samples"], row["Training Samples"]) != (len(fold), len(data) - len(fold)):
            raise ValueError(f"Unexpected fold sizes for stage {stage}, year {row['Test Year']}")
        scores = regression_metrics(actual, predicted)
        np.testing.assert_allclose([row[f"Test {name}"] for name in SCORES.values()],
                                   [scores[key] for key in SCORES], atol=1e-10, rtol=0)
        np.testing.assert_allclose([row["Generalization Gap"], row["Mean Prediction Bias"]],
                                   [row["Test RMSE"] - row["Train RMSE"], (predicted - actual).mean()],
                                   atol=1e-10, rtol=0)


def read_results(folder, prefix=""):
    source = ROOT / "results" / folder
    return (pd.read_csv(source / f"{prefix}metrics.csv", float_precision="round_trip"),
            pd.read_csv(source / f"{prefix}predictions.csv", float_precision="round_trip"))


def load_reused(data):
    rows = []
    folder = "mlp-architecture-loyo"
    architecture_metrics, architecture_predictions = read_results(folder)
    for stage in (1, 2):
        layers, alpha = str(STAGES[stage][1]), STAGES[stage][3]
        metrics = architecture_metrics.loc[architecture_metrics["Architecture"].eq(layers)].drop(columns="Architecture")
        metrics = metrics.assign(Seed=276)
        predictions = architecture_predictions.rename(columns={layers: prediction_column(alpha, 276)})
        verify_reused(metrics, predictions, data, stage, (276,))
        rows.append(metrics.assign(**stage_settings(stage), Source=folder))

    for stage, folder, prefix in ((3, "mlp-regularization-loyo", ""),
                                  (4, "mlp-regularization-extended-loyo", "new_")):
        metrics, predictions = read_results(folder, prefix)
        metrics = metrics.loc[metrics["Alpha"].eq(STAGES[stage][3])]
        verify_reused(metrics, predictions, data, stage, SEEDS)
        rows.append(metrics.assign(**stage_settings(stage), Source=folder))
    return pd.concat(rows, ignore_index=True)


def evaluate_pair(data, stage, seed, choice):
    _, layers, features, alpha = STAGES[stage]
    params = {**choice["params"], "hidden_layer_sizes": layers, "alpha": alpha}
    settings = stage_settings(stage)
    rows = []
    with threadpool_limits(limits=1):
        for year in YEARS:
            is_test = data["year"].eq(year)
            train, test = data.loc[~is_test], data.loc[is_test]
            x_train, y_train = train[features], train[TARGET]
            x_test, y_test = test[features], test[TARGET]
            model = build_model(choice["model"], params, seed)
            start = perf_counter()
            model.fit(x_train, y_train)
            elapsed = perf_counter() - start
            train_prediction = model.predict(x_train)
            test_prediction = model.predict(x_test)

            estimator = model.regressor_.named_steps["model"]
            count = sum(array.size for array in [*estimator.coefs_, *estimator.intercepts_])
            if count != settings["Trainable Parameters"]:
                raise ValueError(f"Unexpected parameter count for stage {stage}")
            row = {**settings, "Seed": seed, "Test Year": year,
                   "Training Samples": len(train), "Testing Samples": len(test)}
            for split, actual, predicted in (
                ("Train", y_train, train_prediction), ("Test", y_test, test_prediction),
            ):
                scores = regression_metrics(actual, predicted)
                row.update({f"{split} {name}": scores[key] for key, name in SCORES.items()})
            row["Training Time (s)"] = elapsed
            row["Iterations"] = estimator.n_iter_
            row["Generalization Gap"] = row["Test RMSE"] - row["Train RMSE"]
            row["Mean Prediction Bias"] = (test_prediction - y_test).mean()
            row["Source"] = "New fit"
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(metrics):
    yearly = metrics.groupby(["Stage", "Test Year"])[["Test RMSE", "Test R²"]].mean()
    seed_rmse = metrics.groupby(["Stage", "Seed"])["Test RMSE"].mean()
    rows = []
    for stage, group in metrics.groupby("Stage"):
        row = stage_settings(stage)
        row.update({f"Mean {metric}": group[metric].mean() for metric in MEANS})
        for name, year in (("RMSE", yearly.loc[stage, "Test RMSE"].idxmax()),
                           ("R²", yearly.loc[stage, "Test R²"].idxmin())):
            row[f"Worst-year {name}"] = yearly.loc[(stage, year), f"Test {name}"]
            row[f"Worst Year for {name}"] = year
        row["Seed RMSE Standard Deviation"] = seed_rmse.loc[stage].std(ddof=1)
        rows.append(row)
    summary = pd.DataFrame(rows)
    rmse = summary["Mean Test RMSE"]
    summary["RMSE Improvement vs Previous (%)"] = 100 * (1 - rmse / rmse.shift())
    summary["RMSE Improvement vs Initial (%)"] = 100 * (1 - rmse / rmse.iloc[0])
    return summary, yearly["Test RMSE"].unstack("Test Year")


def plot_results(summary, yearly, out):
    labels = ["Initial\nMLP", "Architecture\nSelection", "Feature\nSelection", "L2\nRegularization"]
    colors = ["#63758a", "#356b9c", "#147b76", "#603e85"]
    for metric, filename in (("RMSE", "mean_test_rmse_by_stage.png"), ("R²", "mean_test_r2_by_stage.png")):
        figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        values = summary[f"Mean Test {metric}"]
        bars = ax.bar(labels, values, color=colors, width=0.65)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set(title=f"MLP Optimization: Mean Test {metric} by Stage", ylabel=f"Mean Test {metric}",
               ylim=(0, values.max() * 1.16))
        figure.savefig(out / filename, dpi=180)
        plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for split, color in (("Train", "#356b9c"), ("Test", "#a35328")):
        ax.plot(labels, summary[f"Mean {split} RMSE"], marker="o", color=color, label=split)
    ax.set(title="Training and Testing RMSE by Stage", ylabel="Mean RMSE")
    ax.legend()
    figure.savefig(out / "train_and_test_rmse_by_stage.png", dpi=180)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    offsets = [(8, 6), (8, 4), (8, 4), (8, -13)]
    for row, color, offset in zip(summary.to_dict("records"), colors, offsets):
        point = (row["Trainable Parameters"], row["Mean Test RMSE"])
        ax.scatter(*point, color=color, s=64)
        ax.annotate(f"Stage {row['Stage']}", point, xytext=offset, textcoords="offset points")
    ax.margins(x=0.16, y=0.18)
    ax.set(title="Model Complexity vs Prediction Performance",
           xlabel="Trainable Parameters (Weights and Biases)", ylabel="Mean Test RMSE")
    figure.savefig(out / "model_complexity_vs_performance.png", dpi=180)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    image = ax.imshow(yearly, aspect="auto", cmap="viridis_r")
    ax.set(title="Test RMSE by Year and Optimization Stage", xlabel="Held-out Year",
           xticks=range(len(YEARS)), xticklabels=YEARS,
           yticks=range(len(labels)), yticklabels=[name for name, *_ in STAGES.values()])
    for (row, column), value in np.ndenumerate(yearly.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if image.norm(value) > 0.52 else "black")
    figure.colorbar(image, ax=ax, label="Test RMSE (Mean Across Seeds)")
    figure.savefig(out / "test_rmse_by_year_and_stage.png", dpi=180)
    plt.close(figure)


def main():
    out = ROOT / "results/mlp-optimization-summary"
    if out.exists():
        raise FileExistsError(f"Results directory already exists: {out}")
    choice = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]
    if (choice["model"], choice["features"], choice["params"]) != (
        "mlp", FEATURES, {"hidden_layer_sizes": [32], "alpha": 0.01, "learning_rate_init": 0.001},
    ):
        raise ValueError("Fixed MLP settings do not match the completed searches")
    data = load_years(ROOT, YEARS)
    reused = load_reused(data)
    print(f"Verified {len(reused)} previously completed folds", flush=True)

    pairs = [(stage, seed) for stage in (1, 2) for seed in (277, 278)]
    rows = [reused]
    with ProcessPoolExecutor(max_workers=len(pairs)) as executor:
        jobs = {executor.submit(evaluate_pair, data, stage, seed, choice): (stage, seed)
                for stage, seed in pairs}
        for job in as_completed(jobs):
            stage, seed = jobs[job]
            rows.append(job.result())
            print(f"Completed Stage {stage}, seed {seed}: five folds", flush=True)

    metrics = pd.concat(rows, ignore_index=True).set_index(FOLD_KEYS).sort_index()
    expected = pd.MultiIndex.from_product([STAGES, SEEDS, YEARS], names=FOLD_KEYS)
    pd.testing.assert_index_equal(metrics.index, expected)
    metrics = metrics.reset_index()
    summary, yearly = summarize(metrics)
    out.mkdir(exist_ok=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    plot_results(summary, yearly, out)

    fmt = "{:.6f}".format
    print("\nStage Summary (Equal Year and Seed Weights; Sample Seed SD)")
    print(summary.drop(columns=["Input Features", "Hidden Layers"]).to_string(index=False, float_format=fmt, na_rep="—"))
    print("\nTest RMSE by Held-out Year (Mean Across Seeds)")
    print(yearly.to_string(float_format=fmt))


if __name__ == "__main__":
    main()
