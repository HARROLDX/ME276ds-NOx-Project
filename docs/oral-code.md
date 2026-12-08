# Oral exam · 答辩代码入口

**当前 Keras 附件**：[主 Notebook](../code.ipynb) · [长实验 Notebook](../other/full_experiments.ipynb) · [Keras 回归器和中文注释](../src/nox_project/keras_regression.py)。分数及逐折结果见 [Keras 实测表](../results/keras-course)。下列原筛选与消融记录仍可用于说明实验设计。

点击题目后的文件即可在 GitHub 跳到实际代码。所有成员都应能解释整张表。

## Rongqian Zhang · 数据和 OLS

- **哪些列可以进模型？** 用同一小时的九项读数；CO、年份、行号和目标都排除。 [data.py](../src/nox_project/data.py#L14)
- **2015 年的前后半段怎样划？** 按原文件行数对半切。训练只取每个窗口允许的历史记录。 [data.py](../src/nox_project/data.py#L119)
- **线性回归学什么？** 带截距的最小二乘模型用加权和估计浓度，训练使残差平方和最小。 [models.py](../src/nox_project/models.py#L15)

## Bowen Xie · 随机森林和输入选择

- **200、12、1 分别是什么？** 200 棵树、最大深度 12、每个叶子至少一个样本。树各自拟合，最后平均预测。 [fixed_models.json](../configs/fixed_models.json#L20)
- **去掉一项传感器是把那一列设为零吗？** 每次移除一列后，用剩余输入重新训练。结果反映给定其余传感器时的预测效果。 [train_staged.py](../scripts/train_staged.py#L81)

## Zhuoqun Yang · 梯度提升和跨年评估

- **提升树怎样结合？** 每一轮用浅树拟合当前残差，更新幅度乘以学习率。这里用 100 棵深度 3 的树，学习率 0.05。 [models.py](../src/nox_project/models.py#L25)
- **为什么留一年测试不能直接和 2015 后半段比？** 五折轮流留出一整年，前四折的训练包含较晚年份。各年分数等权，并且这些折参与了选参。 [train_leave_one_year_out.py](../scripts/train_leave_one_year_out.py#L31)
- **均值和最差年份如何计算？** 最终配置的主表对五年和三个种子的指标取平均；找最差年份时先将同一年三个种子取平均。 [summarize_mlp_optimization.py](../scripts/summarize_mlp_optimization.py#L124)

## Jiawei Xia · MLP 和 L2

- **怎样预防缩放泄漏？输出是什么单位？** 训练时拟合输入和目标的缩放器。预测会逆变换，恢复到 mg/m³。 [models.py](../src/nox_project/models.py#L35)
- **hidden_layer_sizes 和 alpha 分别控制什么？** 前者确定每层宽度，后者惩罚大权重；max_iter=500 是上限。 [models.py](../src/nox_project/models.py#L31)
- **为什么有 0.003 和 0.5 两个值？** 0.003 是较短时间范围内后期测试、种子 276 的结果；0.5 是扩大搜索后，按五年与三个种子等权评价的结果。 [explore_weak_l2.py](../scripts/explore_weak_l2.py#L41)

## 全员 · 结果解读

- **R² 能解释成准确率吗？** R² 比较模型平方误差与预测评估集均值的平方误差；MAE 和 RMSE 的单位都是 mg/m³。 [metrics.py](../src/nox_project/metrics.py#L9)
