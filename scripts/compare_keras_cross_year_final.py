"""Compare three fixed Keras MLPs using five whole-year holdouts."""

from argparse import ArgumentParser
from itertools import product
from time import perf_counter

from compare_keras_activations import (
    RESULTS,
    ROOT,
    SEEDS,
    TARGET,
    build_model,
    pd,
    plt,
    regression_metrics,
    threadpool_limits,
)
from compare_keras_backward_features import load_baseline as load_activation_baseline
from compare_keras_recent_windows import load_baseline as load_feature_baseline
from nox_project.data import load_years

YEARS = tuple(range(2011, 2016))
MODELS = ("A", "B", "C")
OUT = RESULTS / "cross-year-final-comparison"
ARCHIVE = RESULTS / "sensor-l2/cross-year.csv"
METRICS = [
    "train_rmse", "evaluation_rmse", "mae", "r2", "mean_residual", "pearson_r",
    "training_sample_count", "evaluation_sample_count", "epochs", "training_seconds",
]
COLORS = ["#326567", "#ce8d42", "#69528a"]


def evaluate(name, activation, features, params, train, held, year, seed):
    model = build_model("mlp", {**params, "activation": activation}, seed)
    started = perf_counter()
    model.fit(train[features], train[TARGET])
    elapsed = perf_counter() - started
    prediction = pd.Series(model.predict(held[features]), index=held.index, dtype=float)
    target = held[TARGET]
    scores = regression_metrics(target, prediction)
    return {
        "model": name,
        "activation": activation,
        "input_features": "+".join(features),
        "held_year": year,
        "seed": seed,
        "training_sample_count": len(train),
        "evaluation_sample_count": len(held),
        "effective_l2": params["alpha"] / len(train),
        "train_rmse": regression_metrics(train[TARGET], model.predict(train[features]))["rmse"],
        "evaluation_rmse": scores["rmse"],
        "mae": scores["mae"],
        "r2": scores["r2"],
        "mean_residual": (target - prediction).mean(),
        "pearson_r": target.corr(prediction),
        "epochs": model.regressor_.named_steps["model"].n_iter_,
        "training_seconds": elapsed,
    }


def save_runs(rows):
    temp = OUT / "individual_results.tmp"
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(OUT / "individual_results.csv")


def summarize(runs):
    annual = runs.groupby(["model", "held_year"])[METRICS].agg(["mean", "std"])
    annual.columns = [f"{metric}_{stat}" for metric, stat in annual.columns]
    means = annual.evaluation_rmse_mean.unstack("model")
    annual["rmse_improvement_pct"] = (
        means.rsub(means["A"], axis=0).div(means["A"], axis=0).mul(100).stack()
        .swaplevel()
    )

    # Each year has exactly three seeds, so the mean across 15 runs is equally weighted.
    overall = runs.groupby("model")[METRICS].agg(["mean", "std"])
    overall.columns = [f"{metric}_{stat}" for metric, stat in overall.columns]
    rmse = overall.evaluation_rmse_mean
    overall["rmse_improvement_pct"] = 100 * (rmse.loc["A"] - rmse) / rmse.loc["A"]
    paired = runs.pivot(index=["held_year", "seed"], columns="model", values="evaluation_rmse")
    overall["fold_seed_wins_vs_a"] = paired.lt(paired["A"], axis=0).sum()
    overall["year_wins_vs_a"] = means.lt(means["A"], axis=0).sum()
    overall["worst_rmse"] = annual.groupby(level="model").evaluation_rmse_mean.max()
    overall["worst_rmse_year"] = means.idxmax()
    r2 = annual.r2_mean.unstack("model")
    overall["worst_r2"] = r2.min()
    overall["worst_r2_year"] = r2.idxmin()
    return annual, overall


def save_plots(annual, overall):
    for metric, ylabel, filename in (
        ("evaluation_rmse", "Evaluation RMSE (mg/m³)", "annual_rmse.png"),
        ("r2", "Evaluation R²", "annual_r2.png"),
        ("mean_residual", "Mean residual (mg/m³)", "annual_mean_residual.png"),
    ):
        means = annual[f"{metric}_mean"].unstack("model")
        errors = annual[f"{metric}_std"].unstack("model")
        ax = means.plot.bar(
            yerr=errors, rot=0, capsize=3, color=COLORS, figsize=(9, 4),
        )
        ax.set(xlabel="Held-out year", ylabel=ylabel, title=f"{ylabel} · seed mean ± 1 SD")
        ax.axhline(0, color="#777777", lw=0.8)
        ax.legend(title="Model", ncol=3)
        ax.figure.savefig(OUT / filename, dpi=160, bbox_inches="tight")
        plt.close(ax.figure)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, metric, ylabel in zip(axes, ("evaluation_rmse", "r2"), ("RMSE (mg/m³)", "R²")):
        ax.bar(MODELS, overall[f"{metric}_mean"], color=COLORS)
        ax.set(xlabel="Model", ylabel=ylabel)
    fig.suptitle("Equal-weight means · five years × three seeds")
    fig.savefig(OUT / "overall_rmse_r2.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_report(annual, overall, archive, seven, six, runtime):
    best = overall.evaluation_rmse_mean.idxmin()
    lines = [
        "# 固定 Keras MLP 的跨年度泛化比较", "",
        f"**Model {best} 的五年等权平均 RMSE 最低，"
        f"为 {overall.loc[best, 'evaluation_rmse_mean']:.4f} mg/m³。**", "",
        "## 配置与数据", "",
        f"Model A 使用 ReLU，Model B 使用 Tanh，两者的输入为 {'、'.join(seven)}。"
        f"Model C 使用 Tanh，删除 GTEP 后的输入为 {'、'.join(six)}。"
        "三个模型均使用单层 32 单元隐藏层、线性输出、Glorot uniform 核初始化和零偏置。"
        "Adam 学习率为 0.001，批量为 200，最多 500 轮，每轮打乱样本。"
        "早停监控训练损失，min_delta 为 0.0001，patience 为 10，保留最后一轮权重。"
        "只对 Dense 核使用 L2，α = 0.01，实际系数为 α / n_train。", "",
        "依次留出 2011–2015 的一个完整年度，其他四年全部用于训练。"
        "输入与目标的 StandardScaler 在各折训练行上拟合，预测恢复至 mg/m³ 后再评分。"
        f"使用 {runtime.replace(' and ', ' 和 ')}，三个种子各为 276、277、278，"
        "共计 45 次单核顺序训练。", "",
        "历史 [ReLU 跨年 CSV](../sensor-l2/cross-year.csv) 的特征、结构、α、种子和年度行数"
        f"与本轮 Model A 相符，平均 RMSE 为 {archive.rmse.mean():.4f} mg/m³，"
        f"平均 R² 为 {archive.r2.mean():.4f}。可用归档只保存了汇总指标，缺少逐行预测、"
        "均值残差和 Pearson r，也没有逐折运行环境记录。"
        "因此 Model A 与另外两个模型在同一环境重新训练，历史数字仅用于对照。", "",
        "## 等权汇总", "",
        "每年三个种子等权，每年权重也相同。最差年按该年三种子的平均指标确定。"
        "改善为相对本轮 Model A 的平均 RMSE 降幅。", "",
        "| 模型 | 平均 RMSE | 平均 R² | 最差年 RMSE | 最差年 R² | RMSE 改善 |"
        " 胜出年份 | 胜出年份×种子 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in overall.iterrows():
        lines.append(
            f"| {name} | {row.evaluation_rmse_mean:.4f} | {row.r2_mean:.4f} | "
            f"{row.worst_rmse:.4f} ({int(row.worst_rmse_year)}) | "
            f"{row.worst_r2:.4f} ({int(row.worst_r2_year)}) | {row.rmse_improvement_pct:+.2f}% | "
            f"{int(row.year_wins_vs_a)}/5 | {int(row.fold_seed_wins_vs_a)}/15 |"
        )
    val = overall.evaluation_rmse_mean
    lines.extend([
        "",
        f"单独更换激活函数时，B 相对 A 的平均 RMSE 变化为 {val['B'] - val['A']:+.4f} mg/m³。"
        f"在 Tanh 的基础上删除 GTEP 后，C 相对 B 的平均 RMSE 变化为 "
        f"{val['C'] - val['B']:+.4f} mg/m³。", "",
        "## 逐年误差与偏差", "",
        "残差定义为真实值减预测值，负值表示高估，正值表示低估。"
        "RMSE 和残差的单位为 mg/m³。SD 为该年三个种子的样本标准差。", "",
        "| 留出年 | 模型 | RMSE 均值 ± SD | R² 均值 ± SD | 平均残差 | 方向 | 平均 Pearson r |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: |",
    ])
    for year in YEARS:
        for name in MODELS:
            row = annual.loc[(name, year)]
            direction = "高估" if row.mean_residual_mean < 0 else "低估"
            lines.append(
                f"| {year} | {name} | {row.evaluation_rmse_mean:.4f} ± "
                f"{row.evaluation_rmse_std:.4f} | {row.r2_mean:.4f} ± {row.r2_std:.4f} | "
                f"{row.mean_residual_mean:+.4f} | {direction} | {row.pearson_r_mean:.4f} |"
            )
    lines.extend([
        "", "## 解释限制", "",
        "训练集含其余四年的全部记录，因此评价较早年份时会用到时间上更晚的数据。"
        "这些指标衡量跨年度泛化，严格的未来预测需要按时间先后划分。"
        "此设计比较激活函数和特征组合，无法直接检验近期训练窗口策略。"
        "现有配置曾使用 2015 Early 进行选择，因此评价数据与模型选择过程存在重叠，"
        "不能视为完全独立的无偏泛化估计。本轮未据此开展其他优化。", "",
    ])
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue the same interrupted run")
    args = parser.parse_args()
    seven, params, runtime, _ = load_activation_baseline()
    six, six_params, six_runtime, _ = load_feature_baseline()
    if params != six_params or runtime != six_runtime:
        raise ValueError("Archived model settings differ")
    configs = {"A": ("relu", seven), "B": ("tanh", seven), "C": ("tanh", six)}
    data = load_years(ROOT, YEARS)
    counts = data.groupby("year").size()
    archive = pd.read_csv(ARCHIVE, dtype={"widths": str})
    if (
        len(archive) != 15
        or set(zip(archive.split, archive.seed)) != set(product(YEARS, SEEDS))
        or not archive.widths.eq("-".join(map(str, params["hidden_layer_sizes"]))).all()
        or not archive.omitted.eq("AFDP+CDP").all()
        or not archive.alpha.eq(params["alpha"]).all()
        or not archive.holdout_rows.eq(archive.split.map(counts)).all()
        or not archive.train_rows.eq(len(data) - archive.holdout_rows).all()
    ):
        raise ValueError("The historical comparison does not match the expected baseline")

    OUT.mkdir(exist_ok=args.resume)
    checkpoint = OUT / "individual_results.csv"
    rows = pd.read_csv(checkpoint, float_precision="round_trip").to_dict("records") if (
        args.resume and checkpoint.exists()
    ) else []
    tasks = list(product(YEARS, MODELS, SEEDS))
    completed = [(row["held_year"], row["model"], row["seed"]) for row in rows]
    if completed != tasks[:len(completed)]:
        raise ValueError("Saved results do not match the prefix of the scheduled runs")

    with threadpool_limits(limits=1):
        for year, name, seed in tasks[len(rows):]:
            training = data.loc[data.year.ne(year)]
            held = data.loc[data.year.eq(year)]
            activation, features = configs[name]
            print(f"Training model {name}, held year {year}, seed {seed}", flush=True)
            row = evaluate(name, activation, features, params, training, held, year, seed)
            rows.append(row)
            save_runs(rows)
            print(row, flush=True)

    annual, overall = summarize(pd.DataFrame(rows))
    annual.to_csv(OUT / "annual_results.csv")
    overall.to_csv(OUT / "overall_results.csv")
    save_plots(annual, overall)
    save_report(annual, overall, archive, seven, six, runtime)


if __name__ == "__main__":
    main()
