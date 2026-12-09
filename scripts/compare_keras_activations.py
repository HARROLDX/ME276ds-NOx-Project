"""Compare hidden activations on the archived early-2015 Keras protocol."""

import json
import os
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

# Set limits before importing numerical libraries or initializing TensorFlow.
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    TF_NUM_INTRAOP_THREADS="1",
    TF_NUM_INTEROP_THREADS="1",
    OMP_NUM_THREADS="1",
    TF_CPP_MIN_LOG_LEVEL="2",
    MPLBACKEND="Agg",
)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from nox_project.data import FEATURES, TARGET, load_development  # noqa: E402
from nox_project.metrics import regression_metrics  # noqa: E402
from nox_project.models import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/keras-course"
SELECTION = RESULTS / "sensor-l2/selection.json"
ACTIVATIONS = ("relu", "tanh", "sigmoid")
SEEDS = (276, 277, 278)
METRICS = [
    "train_rmse", "validation_rmse", "validation_mae", "validation_r2",
    "epochs", "training_seconds", "rmse_gap",
]
LABELS = ["ReLU", "Tanh", "Sigmoid"]


def evaluate(train, validation, features, params, activation, seed):
    model = build_model("mlp", {**params, "activation": activation}, seed)
    started = perf_counter()
    model.fit(train[features], train[TARGET])
    elapsed = perf_counter() - started
    train_rmse = regression_metrics(train[TARGET], model.predict(train[features]))["rmse"]
    scores = regression_metrics(validation[TARGET], model.predict(validation[features]))
    return {
        "activation": activation,
        "seed": seed,
        "train_rmse": train_rmse,
        **{f"validation_{metric}": scores[metric] for metric in ("rmse", "mae", "r2")},
        "epochs": model.regressor_.named_steps["model"].n_iter_,
        "training_seconds": elapsed,
        "rmse_gap": scores["rmse"] - train_rmse,
    }


def save_plots(summary, out):
    ax = summary["validation_rmse_mean"].plot.bar(
        yerr=summary["validation_rmse_std"], capsize=5, rot=0,
        color="#326567", figsize=(7, 4),
    )
    ax.set(
        xlabel="", ylabel="Validation RMSE (mg/m³)",
        title="Early-2015 validation RMSE · mean ± 1 SD", xticklabels=LABELS,
    )
    ax.figure.savefig(out / "validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)

    columns = {"train_rmse_mean": "Training", "validation_rmse_mean": "Validation"}
    ax = summary[list(columns)].rename(columns=columns).plot.bar(
        rot=0, color=["#326567", "#ce8d42"], figsize=(7, 4),
    )
    ax.set(
        xlabel="", ylabel="Mean RMSE (mg/m³)", title="Training and validation RMSE",
        xticklabels=LABELS,
    )
    ax.figure.savefig(out / "train_validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def save_report(runs, summary, selected, features, out):
    best = summary["validation_rmse_mean"].idxmin()
    relu_refit = runs.set_index(["activation", "seed"]).loc[("relu", 276), "validation_rmse"]
    lines = [
        "# Keras MLP hidden activation comparison",
        "",
        f"**{LABELS[ACTIVATIONS.index(best)]} had the lowest mean validation RMSE.**",
        "",
        "Each fit used 29,349 records from 2011–2014 and was scored on the first 3,692 "
        "records of 2015. The final 3,692 records were excluded from fitting and scoring. "
        "These results measure performance on the same validation period used to select "
        "the archived architecture, inputs, and penalty.",
        "",
        f"The [archived selection](../sensor-l2/selection.json) specifies {', '.join(features)}, "
        f"a hidden architecture of {selected['widths']}, and α = {selected['alpha']:g}. "
        "The original Keras pipeline fit input and target standardizers on training rows "
        "and inverted the target transform before scoring. All activations used "
        "Glorot uniform kernels, zero biases, a linear output, and an L2 penalty of "
        "α / 29,349 on each Dense kernel. Adam used a learning rate of 0.001, shuffled "
        "batches of 200, and at most 500 epochs. Early stopping monitored training loss "
        "with min_delta = 0.0001, patience = 10, and restore_best_weights = False.",
        "",
        f"Fits ran sequentially on CPU with TensorFlow {version('tensorflow')} and "
        f"Keras {version('keras')}. The seed-276 ReLU refit scored {relu_refit:.4f} mg/m³ "
        f"on validation. The archived fit scored {selected['rmse']:.4f} mg/m³.",
        "",
        "RMSE and gaps are in mg/m³. SD is the sample standard deviation across seeds "
        "276, 277, and 278. Improvement is 100 × (ReLU mean − activation mean) / ReLU mean. "
        "The gap is validation RMSE minus training RMSE.",
        "",
        "| Activation | Training RMSE | Validation RMSE ± SD | Mean gap | Improvement |"
        " Seeds beating ReLU |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, (_, row) in zip(LABELS, summary.iterrows()):
        lines.append(
            f"| {label} | {row.train_rmse_mean:.4f} | "
            f"{row.validation_rmse_mean:.4f} ± {row.validation_rmse_std:.4f} | "
            f"{row.rmse_gap_mean:.4f} | {row.improvement_pct:+.2f}% | "
            f"{int(row.seeds_beating_relu)}/3 |"
        )
    lines.append("")
    for activation, label in zip(ACTIVATIONS[1:], LABELS[1:]):
        row = summary.loc[activation]
        count = int(row.seeds_beating_relu)
        gap_change = row.rmse_gap_mean - summary.loc["relu", "rmse_gap_mean"]
        sd_change = row.validation_rmse_std - summary.loc["relu", "validation_rmse_std"]
        conclusion = "improved consistently across these seeds" if count == 3 else (
            "showed no consistent improvement across these seeds"
        )
        lines.append(
            f"{label} {conclusion}. Its mean gap changed by {gap_change:+.4f} mg/m³ "
            f"and its validation RMSE SD changed by {sd_change:+.4f} mg/m³ relative to ReLU."
        )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    selected = json.loads(SELECTION.read_text())["selected_positive"]
    fixed = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]["params"]
    features = [name for name in FEATURES if name not in selected["omitted"].split("+")]
    params = {
        "hidden_layer_sizes": tuple(map(int, selected["widths"].split("-"))),
        "alpha": selected["alpha"],
        "learning_rate_init": fixed["learning_rate_init"],
    }
    train, validation = load_development(ROOT)
    if (len(train), len(validation)) != (29349, 3692):
        raise ValueError("Unexpected training or validation row count")

    out = RESULTS / "activation-comparison"
    out.mkdir(exist_ok=False)
    rows = []
    with threadpool_limits(limits=1):
        for activation, seed in product(ACTIVATIONS, SEEDS):
            print(f"Training {activation}, seed {seed}", flush=True)
            row = evaluate(train, validation, features, params, activation, seed)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / "individual_results.csv", index=False)
            print(row, flush=True)

    runs = pd.DataFrame(rows)
    summary = runs.groupby("activation")[METRICS].agg(["mean", "std"]).loc[list(ACTIVATIONS)]
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    means = summary["validation_rmse_mean"]
    summary["improvement_pct"] = 100 * (means.loc["relu"] - means) / means.loc["relu"]
    paired = runs.pivot(index="seed", columns="activation", values="validation_rmse")
    summary["seeds_beating_relu"] = paired.lt(paired["relu"], axis=0).sum()
    summary.to_csv(out / "aggregated_results.csv")
    save_plots(summary, out)
    save_report(runs, summary, selected, features, out)


if __name__ == "__main__":
    main()
