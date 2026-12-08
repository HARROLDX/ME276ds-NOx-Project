# Experiment guide · 实验方法

The model estimates hourly NOₓ concentration (mg/m³) from conditions recorded during the same hour. An operator can compare the estimate with the emissions monitor and investigate a large difference. Each row comes from one turbine at a plant in northwestern Türkiye. The five yearly files contain 36,733 rows in chronological order, with dates omitted. [UCI dataset](https://doi.org/10.24432/C5WC95)

模型根据同一小时的环境和机组工况估计 NOₓ 浓度（mg/m³）。运行人员可以将估计值与仪表读数对照，发现偏差后复核设备与记录。数据来自土耳其西北部同一电厂的一台燃气轮机。五个年度文件共 36,733 条记录，保留了时间顺序。

## Current Keras results · 本次 Keras 实测

| Split / 划分 | Inputs, hidden layer, α / 输入、隐藏层、L2 | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| Last half of 2015 / 2015 后半 | 8, 8, 0.003 | 7.965 | 6.542 | 0.165 |
| Last half of 2015 / 2015 后半 | 8, 32, 0 | 7.009 | 5.655 | 0.354 |
| Five held-out years × three seeds / 五年 × 三种子 | 8, 8, 0.5 | 7.351 | 5.475 | 0.504 |

All three configurations omit AFDP. The cross-year row averages fold scores. 在相同任务上更换框架后，数字需要实测。上述三行均来自 TensorFlow/Keras 的独立训练。[Measured results / 实测记录](../results/keras-course)

## Historical experiments · 历史实验

| Data use / 数据用途 | Training / 训练 | Evaluation / 评估 |
|---|---|---|
| Historical model selection / 早期选参 | 2011–2014 · 29,349 | Validation / 验证：2015 first 3,692 rows / 前 3,692 条 |
| Main four-model comparison / 主实验 | Through 2013 (22,191), through 2014 (29,349), or through the first half of 2015 (33,041) / 截至 2013、2014 或 2015 年数据前半段 | Shared test / 统一测试：2015 last 3,692 rows / 后 3,692 条 |
| Staged MLP extensions / MLP 拓展 | Longest window / 最长窗口 · 33,041 | Same last 3,692 rows / 同一批后 3,692 条 |

Nine inputs initially cover ambient conditions (AT, AP, AH) and turbine operation (AFDP, GTEP, TIT, TAT, TEY, CDP). CO remains in the raw files. CO, NOₓ, year and row ID are excluded from model inputs. Model fitting learns scaling from training rows; the MLP also scales its target and converts predictions back to mg/m³. [Data split](../src/nox_project/data.py) · [Model construction](../src/nox_project/models.py)

九项初始输入包括三项环境变量与六项运行变量。原始 CSV 保留 CO，训练和预测只读取选定的输入列。缩放参数在训练行上拟合，MLP 还对训练目标做标准化，预测后还原为浓度单位。

| Selected configuration / 比较条件 (seed 276) | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ |
|---|---:|---:|---:|
| Main MLP / 主实验，32 units, 9 inputs, α = 0.01 | 8.070 | 6.228 | 0.143 |
| Final staged MLP / 主线最终方案，8 units, 8 inputs, α = 0.003 | 7.646 | 6.263 | 0.231 |
| Earlier MLP / 旧路线，32 units, 8 inputs, α = 0 | 7.020 | 5.622 | 0.352 |

RMSE and MAE are in mg/m³. The late-2015 scores informed model choices. A fresh evaluation could freeze both finalists, compare them over a later period and analyze residuals by load and by the level of measured emissions. A discrepancy alone does not identify an instrument fault.

两个误差指标的单位都是 mg/m³。比较配置时多次使用了 2015 年后半段记录，分数反映模型在这批记录上的表现。下一步可固定两个候选配置，在新时段上比较，并按负荷与排放水平检查残差。模型与仪表读数出现差异时，仍需排查原因。

[Historical selection / 早期选参](../results/expanded-s276/protocol.json) · [Four-stage results / 四阶段](../results/staged-four-architectures-s276/metrics.csv) · [Weak L2 / 弱 L2](../results/weak-l2-s276/metrics.csv) · [Earlier 32-unit route / 旧路线](../results/staged-s276/metrics.csv)

## Cross-year check · 跨年检验

A teammate’s [year-comparison contribution](https://github.com/HARROLDX/ME276ds-NOx-Project/commit/8b7b544) adds five folds. Each fold holds out an entire calendar year and fits on the other four. For 2011–2014, the training set therefore includes later years. The original late-2015 study answers a different question: how well earlier readings predict a later block at the same plant.

留一年法每次用其余四年拟合、对一整年评分，然后让五年的分数各占五分之一。对于 2011–2014 年的留出折，这意味着训练集含有更晚的年份。此前的固定参数也参考过 2015 年前半段；因此跨年分数适合比较工况差异，不能代表模型在全新未来时段的误差。

| Cross-year comparison / 跨年比较 | Train RMSE | Held-out RMSE | Held-out MAE | Held-out R² |
|---|---:|---:|---:|---:|
| 32 units · 9 inputs · α = 0.01 | 4.586 | 8.025 | 5.951 | 0.414 |
| 8 units · 9 inputs · α = 0.01 | 5.381 | 7.640 | 5.743 | 0.475 |
| 8 units · omit AFDP · α = 0.01 | 5.462 | 7.094 | 5.295 | 0.541 |
| 8 units · omit AFDP · α = 0.5 | 5.615 | 6.919 | 5.131 | 0.569 |

Each row averages five year scores for each of seeds 276, 277 and 278. The final row's highest seed-averaged annual RMSE was 8.422 in 2014. These folds helped select the settings. The seed-276 four-family comparison on the website uses one seed and has a different baseline.

上表每行来自五年、三个种子，共 15 个分数的等权平均。最后一行按种子取平均后，2014 年误差最大（RMSE 8.422）。选参时已比较过这五折。网页第 3 页的四模型跨年比较只用种子 276，因此基线数值略有不同。

[Four models, one seed / 四模型单种子](../results/leave-one-year-out/summary.csv) · [Four MLP stages, three seeds / 四阶段三种子](../results/mlp-optimization-summary/summary.csv) · [Code / 源码](../scripts/summarize_mlp_optimization.py)
