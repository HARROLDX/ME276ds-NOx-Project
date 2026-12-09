"""Evaluate the four fixed MLP stages on the common late-2015 test block."""

from itertools import product
from math import prod
from time import perf_counter

from compare_keras_activations import (
    RESULTS,
    ROOT,
    SEEDS,
    TARGET,
    build_model,
    load_development,
    pd,
    plt,
    regression_metrics,
    threadpool_limits,
)
from compare_keras_backward_features import load_baseline as load_activation_baseline
from compare_keras_recent_windows import OUT as RECENT
from compare_keras_recent_windows import load_baseline as load_feature_baseline
from nox_project.data import load_test

OUT = RESULTS / "final-stage-evaluation"
STAGES = ("Stage 0", "Stage 1", "Stage 2", "Stage 3")
PLOT_SEED = 276
METRICS = ["train_rmse", "test_rmse", "test_mae", "test_r2", "epochs", "training_seconds"]
METADATA = [
    "input_features", "activation", "training_window", "training_sample_count",
    "trainable_parameter_count", "effective_l2",
]


def load_stages():
    seven, params, runtime, tanh = load_activation_baseline()
    six, recent_params, recent_runtime, six_runs = load_feature_baseline()
    if params != recent_params or runtime != recent_runtime:
        raise ValueError("Prior stage settings or runtime differ")

    activation_runs = pd.read_csv(RESULTS / "activation-comparison/individual_results.csv")
    relu = activation_runs.loc[activation_runs.activation.eq("relu")]
    recent = pd.read_csv(RECENT / "individual_results.csv")
    recent = recent.loc[recent.training_window.eq("2014")]
    if not (
        recent.activation.eq("tanh").all()
        and recent.training_sample_count.eq(7158).all()
        and recent.source.eq("recent-window-comparison").all()
    ):
        raise ValueError("Unexpected archived Stage 3 configuration")

    validation = {}
    for stage, rows in zip(STAGES, (relu, tanh, six_runs, recent)):
        if tuple(sorted(rows.seed)) != SEEDS:
            raise ValueError(f"Unexpected archived seeds for {stage}")
        validation[stage] = rows.set_index("seed").validation_rmse
    return seven, six, params, runtime, pd.DataFrame(validation).sort_index()


def evaluate(stage, train, test, features, activation, window, params, seed):
    model = build_model("mlp", {**params, "activation": activation}, seed)
    started = perf_counter()
    model.fit(train[features], train[TARGET])
    seconds = perf_counter() - started
    estimator = model.regressor_.named_steps["model"]
    parameters = sum(prod(weight.shape) for weight in estimator.model_.trainable_weights)
    test_pred = model.predict(test[features])
    scores = regression_metrics(test[TARGET], test_pred)
    train_rmse = regression_metrics(train[TARGET], model.predict(train[features]))["rmse"]
    row = {
        "model_stage": stage,
        "input_features": "+".join(features),
        "activation": activation,
        "training_window": window,
        "training_sample_count": len(train),
        "trainable_parameter_count": parameters,
        "effective_l2": params["alpha"] / len(train),
        "seed": seed,
        "train_rmse": train_rmse,
        **{f"test_{metric}": scores[metric] for metric in ("rmse", "mae", "r2")},
        "epochs": estimator.n_iter_,
        "training_seconds": seconds,
    }
    predictions = pd.DataFrame({
        "model_stage": stage,
        "seed": seed,
        "row_id": test.row_id.to_numpy(),
        "actual_nox": test[TARGET].to_numpy(),
        "predicted_nox": test_pred,
    })
    return row, predictions


def summarize(runs, validation):
    groups = runs.groupby("model_stage")
    stats = groups[METRICS].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    summary = groups[METADATA].first().join(stats).loc[list(STAGES)]
    summary["validation_rmse_mean"] = validation.mean()
    summary["validation_rmse_std"] = validation.std()
    test = runs.pivot(index="seed", columns="model_stage", values="test_rmse")
    gains = test.rsub(test["Stage 0"], axis=0)
    for split in ("validation", "test"):
        means = summary[f"{split}_rmse_mean"]
        summary[f"{split}_improvement_pct"] = 100 * (means.iloc[0] - means) / means.iloc[0]
    summary["test_seeds_beating_stage_0"] = gains.gt(0).sum()
    return summary, test


def save_plots(summary, predictions):
    for split, title in (("validation", "Early-2015 validation"), ("test", "Late-2015 test")):
        ax = summary[f"{split}_rmse_mean"].plot.bar(
            yerr=summary[f"{split}_rmse_std"], capsize=5, rot=0, color="#326567", figsize=(7, 4),
        )
        ax.set(xlabel="", ylabel="RMSE (mg/m³)", title=f"{title} RMSE · mean ± 1 SD")
        ax.figure.savefig(OUT / f"{split}_rmse.png", dpi=160, bbox_inches="tight")
        plt.close(ax.figure)

    columns = {"train_rmse_mean": "Training", "test_rmse_mean": "Test"}
    ax = summary[list(columns)].rename(columns=columns).plot.bar(
        rot=0, color=["#326567", "#ce8d42"], figsize=(7, 4),
    )
    ax.set(xlabel="", ylabel="Mean RMSE (mg/m³)", title="Training and late-2015 test RMSE")
    ax.figure.savefig(OUT / "train_test_rmse.png", dpi=160, bbox_inches="tight")
    plt.close(ax.figure)

    sample = predictions.loc[predictions.model_stage.eq("Stage 3") & predictions.seed.eq(PLOT_SEED)]
    actual, predicted = sample.actual_nox, sample.predicted_nox
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(actual, predicted, s=10, alpha=0.25, color="#326567", edgecolors="none")
    ax.plot(limits, limits, "--", color="#ce8d42", label="y = x")
    ax.set(
        xlabel="Actual NOx (mg/m³)", ylabel="Predicted NOx (mg/m³)",
        title=f"Stage 3 · late 2015 · seed {PLOT_SEED}",
        xlim=limits, ylim=limits, aspect="equal",
    )
    ax.legend()
    fig.savefig(OUT / "stage_3_actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(actual - predicted, bins=35, color="#326567")
    ax.axvline(0, linestyle="--", color="#ce8d42")
    ax.set(
        xlabel="Residual, actual − predicted (mg/m³)", ylabel="Test records",
        title=f"Stage 3 residuals · late 2015 · seed {PLOT_SEED}",
    )
    fig.savefig(OUT / "stage_3_residual_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_report(summary, validation, test, predictions, runtime):
    best = summary.test_rmse_mean.idxmin()
    lines = [
        "# 六特征 Tanh MLP 优化路径的最终测试评估",
        "",
        f"**{best} 的平均测试 RMSE 最低，为 {summary.loc[best, 'test_rmse_mean']:.4f} mg/m³。**",
        "",
        "## 固定配置与数据划分",
        "",
        "Stage 0 和 Stage 1 的输入为 AT、AP、AH、GTEP、TIT、TAT、TEY，"
        "分别使用 ReLU 和 Tanh。Stage 2 和 Stage 3 使用 Tanh，并从相同输入中删除 GTEP。"
        "四个阶段均使用单层 32 单元隐藏层和线性输出。",
        "",
        "Stage 0–2 使用 2011–2014 全部记录与 2015 Early 重训，共 33,041 条。"
        "Stage 3 使用 2014 全部记录与 2015 Early 重训，共 10,850 条。"
        "Stage 3 的历史验证窗口仅包含 2014 年；加入 2015 Early 是本轮最终重新训练的策略。",
        "",
        f"使用 {runtime.replace(' and ', ' 和 ')}，种子 276、277、278，单核顺序执行 12 次。"
        "每次仅在对应训练行上拟合输入和目标的 StandardScaler，预测逆变换至 mg/m³ 后评分。"
        "四个阶段共用原始顺序的 2015 Late 3,692 条测试记录。",
        "",
        "Dense 核采用 Glorot uniform，偏置初始化为零。Adam 学习率为 0.001，"
        "批量为 200，每轮打乱样本，最多 500 轮。早停监控训练损失，min_delta 为 0.0001，"
        "patience 为 10，保留最后一轮权重。α 固定为 0.01，仅惩罚 Dense 核，"
        f"实际系数为 α / n_train，Stage 0–2 为 {summary.effective_l2.iloc[0]:.4g}，"
        f"Stage 3 为 {summary.effective_l2.iloc[3]:.4g}。",
        "",
        "## 验证与测试结果",
        "",
        "验证列来自前三轮存档，测试列来自本轮重新训练。各项 RMSE 和 MAE 的单位为 mg/m³。"
        "SD 为三个种子的样本标准差。改善百分比为相对同一数据划分上 Stage 0 平均 RMSE 的降幅。",
        "",
        "| 阶段 | 参数量 | 平均训练 RMSE | 历史验证 RMSE ± SD | 测试 RMSE ± SD |"
        " 平均测试 MAE | 平均测试 R² | 验证改善 | 测试改善 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, row in summary.iterrows():
        lines.append(
            f"| {stage} | {int(row.trainable_parameter_count)} | {row.train_rmse_mean:.4f} | "
            f"{row.validation_rmse_mean:.4f} ± {row.validation_rmse_std:.4f} | "
            f"{row.test_rmse_mean:.4f} ± {row.test_rmse_std:.4f} | {row.test_mae_mean:.4f} | "
            f"{row.test_r2_mean:.4f} | {row.validation_improvement_pct:+.2f}% | "
            f"{row.test_improvement_pct:+.2f}% |"
        )
    lines.extend([
        "",
        "相邻阶段的比较采用相同种子。下表的 RMSE 降幅为上一阶段减去当前阶段，正值表示改善。",
        "",
        "| 阶段变化 | 平均验证降幅 | 平均测试降幅 | 测试降幅 276 | 测试降幅 277 |"
        " 测试降幅 278 | 改善种子 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for before, after in zip(STAGES[:-1], STAGES[1:]):
        val_delta = validation[before] - validation[after]
        delta = test[before] - test[after]
        seed_deltas = " | ".join(f"{delta.loc[seed]:+.4f}" for seed in SEEDS)
        lines.append(
            f"| {before} → {after} | {val_delta.mean():+.4f} | {delta.mean():+.4f} | "
            f"{seed_deltas} | {int(delta.gt(0).sum())}/3 |"
        )
    stage3 = summary.loc["Stage 3"]
    sample = predictions.loc[predictions.model_stage.eq("Stage 3") & predictions.seed.eq(PLOT_SEED)]
    residual = sample.actual_nox - sample.predicted_nox
    transferred = [
        f"{before} → {after}" for before, after in zip(STAGES[:-1], STAGES[1:])
        if validation[after].mean() < validation[before].mean()
        and test[after].mean() < test[before].mean()
    ]
    transfer_text = "、".join(transferred) if transferred else "无"
    lines.extend([
        "",
        f"平均验证 RMSE 和平均测试 RMSE 同时下降的相邻阶段为 {transfer_text}。"
        "相邻阶段的测试降幅由重新训练后的模型计算。",
        "",
        f"Stage 3 相对 Stage 0 的平均测试 RMSE 改善为 {stage3.test_improvement_pct:+.2f}%，"
        f"在 {int(stage3.test_seeds_beating_stage_0)}/3 个配对种子上胜出。"
        f"散点图和残差图均使用预先指定的种子 {PLOT_SEED}。"
        f"该次拟合的平均残差（真实值减预测值）为 {residual.mean():+.4f} mg/m³。",
        "",
        "## 解释边界",
        "",
        "前三轮均在同一 2015 Early 验证集上进行模型选择，存在对验证集过拟合的可能。"
        "原始项目已评估过 2015 Late，例如[课程版 Keras 时间顺序结果]"
        "(../keras_chronological.csv)，因此这一时段属于曾被项目使用的测试集。",
        "",
        "本轮在查看新测试结果前锁定四个配置，测试结果仅用于报告。"
        "验证与测试针对不同时间段，且最终重训纳入 2015 Early。"
        "Stage 3 的窗口变化同时涉及年份、样本数量、每轮更新次数与有效 L2 系数。"
        "模型相关性和预测误差的变化不能用来推断物理因果关系。",
        "",
    ])
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    seven, six, params, runtime, validation = load_stages()
    historical, early = load_development(ROOT)
    test = load_test(ROOT)
    expanded = pd.concat([historical, early], ignore_index=True)
    recent = pd.concat([historical.loc[historical.year.eq(2014)], early], ignore_index=True)
    if (len(historical), len(early), len(expanded), len(recent), len(test)) != (
        29349, 3692, 33041, 10850, 3692,
    ) or not set(expanded.row_id).isdisjoint(test.row_id):
        raise ValueError("Unexpected training or test split")
    stages = {
        "Stage 0": (expanded, seven, "relu", "2011–2014 + 2015 Early"),
        "Stage 1": (expanded, seven, "tanh", "2011–2014 + 2015 Early"),
        "Stage 2": (expanded, six, "tanh", "2011–2014 + 2015 Early"),
        "Stage 3": (recent, six, "tanh", "2014 + 2015 Early"),
    }
    OUT.mkdir(exist_ok=False)
    rows, prediction_frames = [], []
    with threadpool_limits(limits=1):
        for stage, seed in product(STAGES, SEEDS):
            print(f"Training {stage}, seed {seed}", flush=True)
            train, features, activation, window = stages[stage]
            row, predictions = evaluate(stage, train, test, features, activation, window, params, seed)
            rows.append(row)
            prediction_frames.append(predictions)
            pd.DataFrame(rows).to_csv(OUT / "individual_results.csv", index=False)
            pd.concat(prediction_frames, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False)
            print(row, flush=True)

    runs = pd.DataFrame(rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary, paired_test = summarize(runs, validation)
    summary.to_csv(OUT / "aggregated_results.csv")
    save_plots(summary, predictions)
    save_report(summary, validation, paired_test, predictions, runtime)


if __name__ == "__main__":
    main()
