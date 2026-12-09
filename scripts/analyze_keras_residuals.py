"""Reproduce residual diagnostics from saved final-stage predictions."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results/keras-course"
STAGE = "Stage 3"
SEEDS = (276, 277, 278)
BLOCK_SIZE = 923


def summarize(group, stage, seed):
    actual, predicted, residual = (group[c] for c in ("actual_nox", "predicted_nox", "residual"))
    mean = residual.mean()
    variance = residual.var(ddof=0)
    mse = residual.pow(2).mean()
    bias = mean**2
    actual_sd, predicted_sd = actual.std(ddof=0), predicted.std(ddof=0)
    correlation = actual.corr(predicted)
    scale = (actual_sd - predicted_sd)**2
    mismatch = 2 * actual_sd * predicted_sd * (1 - correlation)
    centered_mse = (actual - (predicted + mean)).pow(2).mean()
    np.testing.assert_allclose(mse, variance + bias, rtol=1e-12)
    np.testing.assert_allclose(variance, scale + mismatch, rtol=1e-12)
    np.testing.assert_allclose(centered_mse, variance, rtol=1e-12)
    return {
        "model_stage": stage, "seed": seed, "sample_count": len(group),
        "mean_residual": mean, "residual_sd_ddof_0": variance**0.5,
        "mse": mse, "rmse": mse**0.5, "r2": 1 - mse / actual_sd**2,
        "squared_bias": bias, "residual_variance": variance,
        "squared_bias_pct_mse": 100 * bias / mse,
        "mse_identity_error": mse - (variance + bias),
        "pearson_r": correlation, "actual_sd_ddof_0": actual_sd,
        "predicted_sd_ddof_0": predicted_sd, "predicted_actual_sd_ratio": predicted_sd / actual_sd,
        "sd_mismatch_mse": scale, "sd_mismatch_pct_mse": 100 * scale / mse,
        "correlation_mismatch_mse": mismatch,
        "correlation_mismatch_pct_mse": 100 * mismatch / mse,
        "diagnostic_debiased_rmse": centered_mse**0.5,
        "diagnostic_debiased_r2": 1 - centered_mse / actual_sd**2,
    }


def summarize_blocks(predictions):
    rows = []
    for seed, group in predictions.groupby("seed"):
        for block, start in enumerate(range(0, len(group), BLOCK_SIZE), 1):
            part = group.iloc[start:start + BLOCK_SIZE]
            rows.append({
                "seed": seed, "block": block, "sample_count": len(part),
                "first_row_id": part.row_id.iloc[0], "last_row_id": part.row_id.iloc[-1],
                "mean_residual": part.residual.mean(),
                "rmse": part.residual.pow(2).mean()**0.5,
                "mean_actual_nox": part.actual_nox.mean(),
            })
    return pd.DataFrame(rows)


def save(fig, out, name):
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_by_seed(predictions, out):
    residual_label = "Actual − predicted (mg/m³)"
    specifications = [
        ("nox_by_row", "actual and predicted NOx", "NOx (mg/m³)"),
        ("residual_by_row", "residuals in original order", residual_label),
        ("residual_vs_actual", "residual vs. actual NOx", residual_label),
        ("residual_histogram", "residual distribution", "Records"),
    ]
    row_label = "2015 row_id suffix (original record order)"
    bins = np.linspace(predictions.residual.min(), predictions.residual.max(), 41)
    for name, title, ylabel in specifications:
        fig, axes = plt.subplots(
            3, 1, figsize=(10, 7), sharex=True, sharey=True, layout="constrained",
        )
        fig.suptitle(f"{STAGE} · {title}")
        for (seed, group), ax in zip(predictions.groupby("seed"), axes):
            if name == "nox_by_row":
                ax.plot(group.row_number, group.actual_nox, color="#32383d", lw=0.85,
                        label="Actual")
                ax.plot(group.row_number, group.predicted_nox, color="#b56e29", lw=0.8,
                        alpha=0.8, label="Predicted")
            elif name == "residual_by_row":
                ax.plot(group.row_number, group.residual, color="#326567", lw=0.8)
                ax.axhline(0, ls="--", lw=1, color="#777777")
            elif name == "residual_vs_actual":
                ax.scatter(group.actual_nox, group.residual, color="#326567", alpha=0.25,
                           s=8, edgecolors="none")
                ax.axhline(0, ls="--", lw=1, color="#777777")
            else:
                ax.hist(group.residual, bins=bins, color="#326567")
                ax.axvline(0, ls="--", lw=1, color="#777777", label="Zero")
                ax.axvline(group.residual.mean(), lw=1.5, color="#b56e29", label="Mean residual")
            if name in ("nox_by_row", "residual_by_row"):
                for boundary in (4614.5, 5537.5, 6460.5):
                    ax.axvline(boundary, ls=":", lw=0.8, color="#777777")
            ax.set_title(f"Seed {seed}", loc="left", fontsize=10)
            ax.set_ylabel(ylabel)
        if name in ("nox_by_row", "residual_histogram"):
            axes[0].legend(loc="upper right")
        axes[-1].set_xlabel({
            "residual_vs_actual": "Actual NOx (mg/m³)",
            "residual_histogram": residual_label,
        }.get(name, row_label))
        save(fig, out, f"stage_3_{name}.png")


def plot_blocks(blocks, out):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    fig.suptitle("Stage 3 · four consecutive blocks of 923 test records")
    metrics = (
        ("mean_residual", "Mean residual (mg/m³)"),
        ("rmse", "RMSE (mg/m³)"),
        ("mean_actual_nox", "Mean actual NOx (mg/m³)"),
    )
    for ax, (field, label) in zip(axes, metrics):
        if field == "mean_actual_nox":
            ax.bar(range(1, 5), blocks.loc[blocks.seed.eq(SEEDS[0]), field],
                   color="#326567", width=0.7)
            ax.set_ylim(bottom=0)
        else:
            colors = ("#326567", "#b56e29", "#69528a")
            for (seed, group), color, offset in zip(blocks.groupby("seed"), colors, (-0.22, 0, 0.22)):
                ax.bar(group.block + offset, group[field], color=color, width=0.21,
                       label=f"Seed {seed}")
            ax.axhline(0, color="#777777", lw=1)
        ax.set_ylabel(label)
    axes[0].legend(ncol=3)
    axes[-1].set(
        xticks=range(1, 5), xticklabels=["3692–4614", "4615–5537", "5538–6460", "6461–7383"],
        xlabel="2015 row_id suffix range",
    )
    save(fig, out, "stage_3_block_comparison.png")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=RESULTS / "final-stage-evaluation/test_predictions.csv")
    parser.add_argument("--out", type=Path, default=RESULTS / "residual-analysis")
    args = parser.parse_args()
    data = pd.read_csv(args.predictions, float_precision="round_trip")
    expected = set(product((f"Stage {i}" for i in range(4)), SEEDS))
    if (
        set(zip(data.model_stage, data.seed)) != expected
        or data.duplicated(["model_stage", "seed", "row_id"]).any()
        or not data.row_id.str.fullmatch(r"2015:\d+").all()
        or not np.isfinite(data[["actual_nox", "predicted_nox"]]).all().all()
    ):
        raise ValueError("Unexpected final-stage prediction records")
    data["row_number"] = data.row_id.str.split(":").str[1].astype(int)
    data = data.sort_values(["model_stage", "seed", "row_number"])
    data["residual"] = data.actual_nox - data.predicted_nox

    rows = []
    reference = data.loc[data.model_stage.eq("Stage 0") & data.seed.eq(SEEDS[0]), "actual_nox"]
    for (stage, seed), group in data.groupby(["model_stage", "seed"]):
        np.testing.assert_array_equal(group.row_number, np.arange(3692, 7384))
        np.testing.assert_array_equal(group.actual_nox, reference)
        rows.append(summarize(group, stage, seed))
    stage3 = data.loc[data.model_stage.eq(STAGE)]
    blocks = summarize_blocks(stage3)

    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(args.out / "residual_metrics.csv", index=False)
    blocks.to_csv(args.out / "stage_3_block_metrics.csv", index=False)
    plot_by_seed(stage3, args.out)
    plot_blocks(blocks, args.out)


if __name__ == "__main__":
    main()
