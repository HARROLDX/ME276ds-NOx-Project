# Experiment guide · 实验方法

The model estimates hourly NOₓ concentration (mg/m³) from conditions recorded during the same hour. An operator can compare the estimate with the emissions monitor and investigate a large difference. Each row comes from one turbine at a plant in northwestern Türkiye. The five yearly files contain 36,733 rows in chronological order, with dates omitted. [UCI dataset](https://doi.org/10.24432/C5WC95)

模型根据同一小时的环境和机组工况估计 NOₓ 浓度（mg/m³）。运行人员可以将估计值与仪表读数对照，发现偏差后复核设备与记录。数据来自土耳其西北部同一电厂的一台燃气轮机。五个年度文件共 36,733 条记录，保留了时间顺序。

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
