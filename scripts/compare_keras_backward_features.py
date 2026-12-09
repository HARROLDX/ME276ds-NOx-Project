"""Run one backward removal step from the seven-input Tanh MLP."""

import json
from importlib.metadata import version
from itertools import product

from compare_keras_activations import (
    FEATURES,
    METRICS,
    RESULTS,
    ROOT,
    SEEDS,
    SELECTION,
    evaluate,
    load_development,
    pd,
    plt,
    threadpool_limits,
)

BASELINE = "none"
ACTIVATION = "tanh"
PREVIOUS = RESULTS / "activation-comparison"
OUT = RESULTS / "backward-feature-selection"


def load_baseline():
    selected = json.loads(SELECTION.read_text())["selected_positive"]
    fixed = json.loads((ROOT / "configs/fixed_models.json").read_text())["mlp"]["params"]
    features = [name for name in FEATURES if name not in selected["omitted"].split("+")]
    params = {
        "hidden_layer_sizes": tuple(map(int, selected["widths"].split("-"))),
        "alpha": selected["alpha"],
        "learning_rate_init": fixed["learning_rate_init"],
    }
    # The activation report records the split, configuration and runtime used for the CSV.
    if features != ["AT", "AP", "AH", "GTEP", "TIT", "TAT", "TEY"] or params != {
        "hidden_layer_sizes": (32,), "alpha": 0.01, "learning_rate_init": 0.001,
    }:
        raise ValueError("Current configuration differs from the archived Tanh baseline")
    runtime = f"TensorFlow {version('tensorflow')} and Keras {version('keras')}"
    report = (PREVIOUS / "report.md").read_text(encoding="utf-8")
    if runtime not in report or ", ".join(features) not in report:
        raise ValueError("Current environment or features differ from the activation report")
    if "29,349 records from 2011–2014" not in report or "3,692 records of 2015" not in report:
        raise ValueError("Unexpected archived data split")
    previous = pd.read_csv(PREVIOUS / "individual_results.csv", float_precision="round_trip")
    baseline = previous.loc[previous.activation.eq(ACTIVATION)].sort_values("seed")
    recorded = pd.read_csv(PREVIOUS / "aggregated_results.csv").set_index("activation")
    if tuple(baseline.seed) != SEEDS:
        raise ValueError("Expected one archived Tanh baseline result per seed")
    for stat, values in (("mean", baseline[METRICS].mean()), ("std", baseline[METRICS].std())):
        expected = recorded.loc[ACTIVATION, [f"{metric}_{stat}" for metric in METRICS]]
        if not all(abs(values.to_numpy() - expected.to_numpy()) < 1e-9):
            raise ValueError("Archived Tanh runs do not match their recorded aggregate")
    return features, params, runtime, baseline


def save_individual(runs):
    temp = OUT / "individual_results.tmp"
    runs.to_csv(temp, index=False)
    temp.replace(OUT / "individual_results.csv")


def summarize(runs, groups):
    summary = runs.groupby("removed_feature")[METRICS].agg(["mean", "std"]).loc[groups]
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "retained_features", runs.groupby("removed_feature").retained_features.first())
    paired_rmse = runs.pivot(index="seed", columns="removed_feature", values="validation_rmse")
    gain = paired_rmse.rsub(paired_rmse[BASELINE], axis=0)
    means = summary.validation_rmse_mean
    summary["improvement_pct"] = 100 * (means.loc[BASELINE] - means) / means.loc[BASELINE]
    summary["seeds_beating_baseline"] = gain.gt(0).sum()
    return summary, gain


def save_plots(summary):
    labels = ["7 inputs"] + [f"−{feature}" for feature in summary.index[1:]]
    ax = summary.validation_rmse_mean.plot.bar(
        yerr=summary.validation_rmse_std, capsize=4, rot=0,
        color=["#ce8d42"] + ["#326567"] * (len(summary) - 1), figsize=(9, 4),
    )
    ax.set(
        xlabel="Removed feature", ylabel="Validation RMSE (mg/m³)",
        title="Early-2015 validation RMSE · mean ± 1 SD", xticklabels=labels,
    )
    ax.figure.savefig(OUT / "validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)

    columns = {"train_rmse_mean": "Training", "validation_rmse_mean": "Validation"}
    ax = summary[list(columns)].rename(columns=columns).plot.bar(
        rot=0, color=["#326567", "#ce8d42"], figsize=(9, 4),
    )
    ax.set(
        xlabel="Removed feature", ylabel="Mean RMSE (mg/m³)",
        title="Training and validation RMSE", xticklabels=labels,
    )
    ax.figure.savefig(OUT / "train_validation_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def save_report(summary, gain, runtime):
    candidates = summary.drop(index=BASELINE).sort_values("validation_rmse_mean")
    best = candidates.iloc[0]
    stable = candidates[candidates.seeds_beating_baseline.eq(len(SEEDS))]
    lines = [
        "# Tanh MLP 后向特征选择",
        "",
        f"六特征方案中，删除 **{best.name}** 的平均验证 RMSE 最低，"
        f"为 **{best.validation_rmse_mean:.4f} mg/m³**，"
        f"相对基准改善 **{best.improvement_pct:+.2f}%**，"
        f"在 {int(best.seeds_beating_baseline)}/3 个配对种子上胜出。",
        "",
    ]
    if stable.empty:
        lines.append("七种删除方案均未在三个配对种子上同时降低验证 RMSE，建议保留七特征基准。")
    else:
        lines.append(
            f"删除 **{stable.index[0]}** 在三个配对种子上均优于基准，"
            "且在满足该条件的方案中平均验证 RMSE 最低。建议将其作为六特征候选。"
        )
    lines.extend([
        "",
        "## 实验设置",
        "",
        "复用[上一轮 Tanh 的三个原始结果](../activation-comparison/individual_results.csv)。"
        "基准使用 AT、AP、AH、GTEP、TIT、TAT、TEY。每种新方案只删除其中一个特征，"
        f"按种子 276、277、278 依次在单核 CPU 上训练，共 21 次。环境使用 {runtime}。",
        "",
        "所有拟合使用 2011–2014 年的 29,349 条记录。验证集为 2015 年文件前 3,692 行，"
        "后 3,692 行排除在训练、模型选择和评分之外。输入与目标的 StandardScaler"
        " 均在训练集拟合，预测恢复到 mg/m³ 后再计算指标。",
        "",
        "网络包含一个 32 单元 Tanh 隐藏层和一个线性输出单元。Dense 层使用 Glorot uniform"
        " 核初始化和零偏置，两个 Dense 层的核均使用 α / 29,349 的 L2 系数，α = 0.01。"
        "Adam 学习率为 0.001，每轮打乱样本，批量为 200，最多训练 500 轮。"
        "早停监控训练损失，min_delta 为 0.0001，patience 为 10，保留最后一轮权重。",
        "",
        "## 比较结果",
        "",
        "表格按平均验证 RMSE 排序，基准列在首行。SD 为三种子样本标准差。"
        "差距为验证 RMSE 减去训练 RMSE。配对改善为同种子的基准 RMSE 减去删除方案 RMSE，"
        "正值表示删除后误差下降。百分比为平均验证 RMSE 的相对降幅。",
        "",
        "| 删除特征 | 平均训练 RMSE | 验证 RMSE 均值 ± SD | 平均差距 | 改善 |"
        " 种子 276 | 种子 277 | 种子 278 | 胜出种子 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for feature in [BASELINE, *candidates.index]:
        row = summary.loc[feature]
        label = "七特征基准" if feature == BASELINE else feature
        paired = " | ".join(f"{gain.loc[seed, feature]:+.4f}" for seed in SEEDS)
        lines.append(
            f"| {label} | {row.train_rmse_mean:.4f} | "
            f"{row.validation_rmse_mean:.4f} ± {row.validation_rmse_std:.4f} | "
            f"{row.rmse_gap_mean:.4f} | {row.improvement_pct:+.2f}% | {paired} | "
            f"{int(row.seeds_beating_baseline)}/3 |"
        )
    baseline = summary.loc[BASELINE]
    lines.extend([
        "",
        f"七特征基准的平均差距为 {baseline.rmse_gap_mean:.4f} mg/m³，"
        f"验证 RMSE 的 SD 为 {baseline.validation_rmse_std:.4f} mg/m³。"
        f"删除 {best.name} 后，两者分别为 {best.rmse_gap_mean:.4f} 和 "
        f"{best.validation_rmse_std:.4f} mg/m³。",
        "",
        "三种子比较反映固定验证时段内的训练随机性。该时段也用于前两轮模型选择，"
        "因此此处的改善属于开发集结果。逐次训练和完整指标汇总见 CSV。",
        "",
    ])
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    features, params, runtime, baseline = load_baseline()
    train, validation = load_development(ROOT)
    if (len(train), len(validation)) != (29349, 3692):
        raise ValueError("Unexpected training or validation row count")

    OUT.mkdir(exist_ok=False)
    baseline = baseline.assign(
        removed_feature=BASELINE, retained_features="+".join(features),
        source="activation-comparison",
    )
    columns = ["removed_feature", "retained_features", "source", "activation", "seed", *METRICS]
    rows = baseline[columns].to_dict("records")
    save_individual(pd.DataFrame(rows, columns=columns))
    with threadpool_limits(limits=1):
        for removed, seed in product(features, SEEDS):
            retained = [feature for feature in features if feature != removed]
            print(f"Removing {removed}, seed {seed}", flush=True)
            row = evaluate(train, validation, retained, params, ACTIVATION, seed)
            rows.append({
                "removed_feature": removed, "retained_features": "+".join(retained),
                "source": "backward-feature-selection", **row,
            })
            save_individual(pd.DataFrame(rows, columns=columns))
            print(row, flush=True)

    runs = pd.DataFrame(rows, columns=columns)
    summary, gain = summarize(runs, [BASELINE, *features])
    summary.to_csv(OUT / "aggregated_results.csv")
    save_plots(summary)
    save_report(summary, gain, runtime)


if __name__ == "__main__":
    main()
