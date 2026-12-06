"""Summarize and plot the original gas turbine measurements by year."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nox_project.data import FEATURES, TARGET, load_years, partition_holdout

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2011, 2012, 2013, 2014, 2015)
VARIABLES = [*FEATURES, TARGET]
STAT_NAMES = {
    "count": "Count", "mean": "Mean", "std": "Standard Deviation",
    "min": "Minimum", "25%": "25th Percentile", "50%": "Median",
    "75%": "75th Percentile", "max": "Maximum",
}


def summarize(groups, group_name):
    return pd.concat(
        {label: frame[VARIABLES].describe().T.rename(columns=STAT_NAMES)
         for label, frame in groups.items()},
        names=[group_name, "Variable"],
    )


def save(figure, path):
    figure.savefig(path, dpi=160)
    plt.close(figure)


def boxplots(groups, variables, grid, title, group_label, path):
    rows, columns = grid
    figure, axes = plt.subplots(
        rows, columns, figsize=(4 * columns + 1, 3 * rows + 1),
        squeeze=False, layout="constrained",
    )
    figure.suptitle(title)
    for ax, variable in zip(axes.flat, variables):
        ax.boxplot([frame[variable] for frame in groups.values()], tick_labels=list(groups),
                   flierprops={"markersize": 1, "alpha": 0.3})
        ax.set(xlabel=group_label, ylabel=variable, title=variable)
    save(figure, path)


def plot_nox(groups, stats, out):
    bins = np.histogram_bin_edges(pd.concat([frame[TARGET] for frame in groups.values()]), bins=40)
    figure, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for year, frame in groups.items():
        ax.hist(frame[TARGET], bins=bins, density=True, histtype="step", linewidth=1.5, label=year)
    ax.set(title="NOX Histogram by Year", xlabel="NOX (mg/m³)", ylabel="Probability Density")
    ax.legend(title="Year")
    save(figure, out / "nox_histogram.png")

    boxplots(groups, [TARGET], (1, 1), "NOX Boxplot by Year", "Year", out / "nox_boxplot.png")

    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.errorbar(stats.index, stats["Mean"], yerr=stats["Standard Deviation"], fmt="o", capsize=6)
    ax.set(title="NOX Mean and Standard Deviation by Year", xlabel="Year",
           ylabel="NOX Mean ± 1 Standard Deviation (mg/m³)", xticks=list(groups))
    save(figure, out / "nox_mean_std.png")


def plot_correlations(correlations, path):
    figure, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set(title="Pearson Correlation of Input Features with NOX by Year", xlabel="Input Feature",
           ylabel="Year", xticks=range(len(FEATURES)), xticklabels=FEATURES,
           yticks=range(len(correlations)), yticklabels=correlations.index)
    for (row, column), value in np.ndenumerate(correlations.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 else "black")
    figure.colorbar(image, ax=ax, label="Pearson r")
    save(figure, path)


def main():
    out = ROOT / "results/yearly-distribution"
    out.mkdir(exist_ok=False)
    original = load_years(ROOT, YEARS)
    years = dict(tuple(original.groupby("year", sort=False)))
    first, second = partition_holdout(years[2015])
    halves = {"First Half": first, "Second Half": second}

    yearly_stats = summarize(years, "Year")
    half_stats = summarize(halves, "2015 Segment")
    correlations = pd.DataFrame.from_dict(
        {year: frame[FEATURES].corrwith(frame[TARGET], method="pearson")
         for year, frame in years.items()}, orient="index",
    ).rename_axis("Year")
    yearly_stats.to_csv(out / "yearly_statistics.csv")
    half_stats.to_csv(out / "2015_half_statistics.csv")
    correlations.to_csv(out / "yearly_pearson_correlations.csv")

    nox_stats = yearly_stats.xs(TARGET, level="Variable")
    plot_nox(years, nox_stats, out)
    boxplots(years, FEATURES, (3, 3), "Input Feature Boxplots by Year", "Year",
             out / "input_feature_boxplots.png")
    plot_correlations(correlations, out / "yearly_pearson_heatmap.png")
    boxplots(halves, VARIABLES, (2, 5), "2015 Distribution by Original Row Order", "2015 Segment",
             out / "2015_half_boxplots.png")

    print("Yearly NOX Statistics")
    print(nox_stats.to_string(float_format="{:.3f}".format))
    print("\nYearly Input Feature Means")
    print(yearly_stats["Mean"].unstack()[FEATURES].to_string(float_format="{:.3f}".format))
    print("\nYearly Pearson Correlations with NOX")
    print(correlations.to_string(float_format="{:.3f}".format))
    print(f"\n2015 Half Comparison ({len(first)} first-half rows, {len(second)} second-half rows)")
    print(half_stats[["Mean", "Standard Deviation", "Median"]].unstack(level=0)
          .reindex(VARIABLES).to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
