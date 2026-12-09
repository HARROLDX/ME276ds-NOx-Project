"""Compare nested training windows for the selected six-input Keras MLP."""

from itertools import product

from compare_keras_activations import (
    METRICS,
    RESULTS,
    ROOT,
    SEEDS,
    evaluate,
    load_development,
    pd,
    plt,
    threadpool_limits,
)
from compare_keras_backward_features import ACTIVATION
from compare_keras_backward_features import OUT as BACKWARD
from compare_keras_backward_features import load_baseline as load_activation_baseline

BASELINE = "2011–2014"
WINDOWS = {
    BASELINE: (2011, 29349),
    "2012–2014": (2012, 21938),
    "2013–2014": (2013, 14310),
    "2014": (2014, 7158),
}
OUT = RESULTS / "recent-window-comparison"


def load_baseline():
    original_features, params, runtime, _ = load_activation_baseline()
    previous = pd.read_csv(BACKWARD / "individual_results.csv", float_precision="round_trip")
    baseline = previous.loc[previous.removed_feature.eq("GTEP")].sort_values("seed")
    features = [feature for feature in original_features if feature != "GTEP"]
    if (
        tuple(baseline.seed) != SEEDS
        or not baseline.activation.eq(ACTIVATION).all()
        or not baseline.retained_features.eq("+".join(features)).all()
        or not baseline.source.eq("backward-feature-selection").all()
    ):
        raise ValueError("Unexpected six-input baseline rows")

    report = (BACKWARD / "report.md").read_text(encoding="utf-8")
    if runtime not in report or "2011–2014 年的 29,349 条记录" not in report:
        raise ValueError("Baseline runtime or training split differs")
    if "2015 年文件前 3,692 行" not in report:
        raise ValueError("Baseline validation split differs")
    recorded = pd.read_csv(BACKWARD / "aggregated_results.csv").set_index("removed_feature")
    for stat, values in (("mean", baseline[METRICS].mean()), ("std", baseline[METRICS].std())):
        expected = recorded.loc["GTEP", [f"{metric}_{stat}" for metric in METRICS]]
        if not all(abs(values.to_numpy() - expected.to_numpy()) < 1e-9):
            raise ValueError("Baseline rows do not match their archived aggregate")
    return features, params, runtime, baseline


def summarize(runs):
    groups = runs.groupby("training_window")
    summary = groups[METRICS].agg(["mean", "std"]).loc[list(WINDOWS)]
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "training_sample_count", groups.training_sample_count.first())
    summary.insert(1, "effective_l2", groups.effective_l2.first())
    paired = runs.pivot(index="seed", columns="training_window", values="validation_rmse")
    gains = paired.rsub(paired[BASELINE], axis=0)
    means = summary.validation_rmse_mean
    summary["improvement_pct"] = 100 * (means.loc[BASELINE] - means) / means.loc[BASELINE]
    summary["seeds_beating_baseline"] = gains.gt(0).sum()
    return summary, gains


def save_plots(summary):
    ordered = summary.sort_values("training_sample_count")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        ordered.training_sample_count, ordered.validation_rmse_mean,
        yerr=ordered.validation_rmse_std, fmt="o-", color="#326567", capsize=5,
    )
    ax.set(
        xlabel="Training sample count", ylabel="Validation RMSE (mg/m³)",
        title="Early-2015 validation RMSE · mean ± 1 SD",
        xticks=ordered.training_sample_count,
        xticklabels=[f"{count:,}" for count in ordered.training_sample_count],
    )
    fig.savefig(OUT / "sample_count_validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    columns = {"train_rmse_mean": "Training", "validation_rmse_mean": "Validation"}
    ax = summary[list(columns)].rename(columns=columns).plot.bar(
        rot=0, color=["#326567", "#ce8d42"], figsize=(8, 4),
    )
    ax.set(
        xlabel="Training window", ylabel="Mean RMSE (mg/m³)",
        title="Training and validation RMSE",
    )
    ax.figure.savefig(OUT / "train_validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def save_report(summary, gains, features, runtime):
    candidates = summary.drop(index=BASELINE).sort_values("validation_rmse_mean")
    stable = candidates[candidates.seeds_beating_baseline.eq(len(SEEDS))]
    best = summary.validation_rmse_mean.idxmin()
    lines = ["# 六特征 Tanh MLP 近期训练窗口比较", ""]
    if stable.empty:
        lines.append("**建议保留 2011–2014 训练窗口。** 三种较短窗口均未在三个配对种子上同时改善。")
    else:
        recommended = stable.index[0]
        lines.append(
            f"**建议采用 {recommended} 训练窗口。** 该窗口在三个配对种子上均优于基准，"
            "且在满足该条件的窗口中平均验证 RMSE 最低。"
        )
    lines.extend([
        "",
        f"全部窗口中，{best} 的平均验证 RMSE 最低，为 "
        f"{summary.loc[best, 'validation_rmse_mean']:.4f} mg/m³。",
        "",
        "## 实验设置",
        "",
        "复用[上一轮删除 GTEP 的三个结果](../backward-feature-selection/individual_results.csv)。"
        f"输入保持为 {'、'.join(features)}。三个较短窗口各用种子 276、277、278 "
        f"在单核 CPU 上顺序重训，共九次。运行环境为 {runtime.replace(' and ', ' 和 ')}。",
        "",
        "所有窗口都在 2015 年文件前 3,692 行上评分，后 3,692 行排除在训练、选择和评分之外。"
        "每次拟合都在对应的训练窗口上单独拟合输入与目标的 StandardScaler，预测恢复为 mg/m³ 后评分。",
        "",
        "沿用一层 32 单元 Tanh 隐藏层、线性输出、Glorot uniform 核初始化、零偏置、"
        "Adam（学习率 0.001）、批量 200、每轮打乱样本和最多 500 轮。"
        "早停监控训练损失，min_delta 为 0.0001，patience 为 10，保留最后一轮权重。",
        "",
        "## 结果",
        "",
        "RMSE 与差距均以 mg/m³ 计。SD 是三种子的样本标准差。差距为验证 RMSE 减去训练 RMSE。"
        "配对改善为同种子下基准窗口的验证 RMSE 减去当前窗口的验证 RMSE，正值表示改善。"
        "百分比以基准窗口的平均验证 RMSE 为分母。",
        "",
        "| 训练窗口 | 样本数 | 平均训练 RMSE | 验证 RMSE 均值 ± SD | 平均差距 | 改善 |"
        " 种子 276 | 种子 277 | 种子 278 | 胜出种子 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for window, row in summary.iterrows():
        paired = " | ".join(f"{gains.loc[seed, window]:+.4f}" for seed in SEEDS)
        lines.append(
            f"| {window} | {int(row.training_sample_count):,} | {row.train_rmse_mean:.4f} | "
            f"{row.validation_rmse_mean:.4f} ± {row.validation_rmse_std:.4f} | "
            f"{row.rmse_gap_mean:.4f} | {row.improvement_pct:+.2f}% | {paired} | "
            f"{int(row.seeds_beating_baseline)}/3 |"
        )
    lines.extend(["", "## 解释与限制", ""])
    for window, row in candidates.iterrows():
        gap_change = row.rmse_gap_mean - summary.loc[BASELINE, "rmse_gap_mean"]
        lines.append(
            f"- {window} 的平均验证 RMSE 相对基准改善 {row.improvement_pct:+.2f}%，"
            f"在 {int(row.seeds_beating_baseline)}/3 个种子上降低，"
            f"平均训练–验证差距变化 {gap_change:+.4f} mg/m³。"
        )
    penalties = "、".join(
        f"{window} 为 {row.effective_l2:.3g}" for window, row in summary.iterrows()
    )
    lines.extend([
        "",
        f"固定 α = 0.01。每层 Dense 核的实际 L2 系数仍为 α / n_train，偏置不受罚。"
        f"四个窗口的系数分别是 {penalties}。样本越少，实际系数越大。",
        "",
        "缩短窗口同时移除了较早数据、减少了样本，并改变了有效 L2 系数和每轮批次数。"
        "当前比较无法单独识别数据新旧程度或样本量的作用。训练 RMSE 也对应各自的训练样本。"
        "三个种子的结果反映同一开发验证时段上的训练随机性，该时段也用于此前的模型选择。",
        "",
    ])
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    features, params, runtime, baseline = load_baseline()
    historical, validation = load_development(ROOT)
    windows = {
        window: historical.loc[historical.year.ge(start)]
        for window, (start, _) in WINDOWS.items()
    }
    if len(validation) != 3692 or any(
        len(windows[window]) != count for window, (_, count) in WINDOWS.items()
    ):
        raise ValueError("Unexpected training or validation row count")

    OUT.mkdir(exist_ok=False)
    columns = [
        "training_window", "training_sample_count", "effective_l2", "source",
        "activation", "seed", *METRICS,
    ]
    baseline = baseline.assign(
        training_window=BASELINE, training_sample_count=len(historical),
        effective_l2=params["alpha"] / len(historical),
    )
    rows = baseline[columns].to_dict("records")
    with threadpool_limits(limits=1):
        for window, seed in product(list(WINDOWS)[1:], SEEDS):
            train = windows[window]
            print(f"Training {window}, seed {seed}", flush=True)
            row = evaluate(train, validation, features, params, ACTIVATION, seed)
            rows.append({
                "training_window": window, "training_sample_count": len(train),
                "effective_l2": params["alpha"] / len(train),
                "source": "recent-window-comparison", **row,
            })
            runs = pd.DataFrame(rows, columns=columns)
            temp = OUT / "individual_results.tmp"
            runs.to_csv(temp, index=False)
            temp.replace(OUT / "individual_results.csv")
            print(row, flush=True)

    summary, gains = summarize(runs)
    summary.to_csv(OUT / "aggregated_results.csv")
    save_plots(summary)
    save_report(summary, gains, features, runtime)


if __name__ == "__main__":
    main()
