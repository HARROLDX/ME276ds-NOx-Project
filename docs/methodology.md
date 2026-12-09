# Experiment guide · 实验方法

The model estimates hourly NOₓ concentration (mg/m³) from conditions recorded during the same hour. An operator can compare the estimate with the emissions monitor and investigate a large difference. Each row comes from one turbine at a plant in northwestern Türkiye. The five yearly files contain 36,733 rows in chronological order, with dates omitted. [UCI dataset](https://doi.org/10.24432/C5WC95)

模型根据同一小时的环境和机组工况估计 NOₓ 浓度（mg/m³）。运行人员可以将估计值与仪表读数对照，发现偏差后复核设备与记录。数据来自土耳其西北部同一电厂的一台燃气轮机。五个年度文件共 36,733 条记录，保留了时间顺序。

## Current Keras results · 本次 Keras 实测

| Split / 划分 | Inputs, hidden layer, α / 输入、隐藏层、L2 | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| Last half of 2015 / 2015 后半 | 8, 8, 0.003 | 7.965 | 6.542 | 0.165 |
| Last half of 2015 / 2015 后半 | 8, 32, 0 | 7.009 | 5.655 | 0.354 |
| Five held-out years × three seeds / 五年 × 三种子 | 8, 8, 0.5 | 7.351 | 5.475 | 0.504 |

All three configurations omit AFDP. The cross-year row averages fold scores. 上述三行均来自 TensorFlow/Keras 的独立训练。[Measured results / 实测记录](../results/keras-course)

We trained four models on 2011–2014 and scored the first 3,692 records of 2015. Validation RMSE was 8.190 for OLS, 9.939 for random forest, 8.609 for boosting and 9.220 for the 32-unit Keras MLP. For the architecture, AFDP and penalty comparisons, we added these 3,692 rows to training and scored the last 3,692 rows of 2015. Each sensitivity comparison changes one setting at a time. The cross-year study independently fits a prespecified eight-unit model for five held-out years and three seeds.

四模型验证使用 2015 年前半段；比较网络结构、传感器与 L2 时把前半段加入训练，改在后半段评估。固定九输入和 α=0.01 时，64→32 在四种结构中最低（7.564）。固定 8 节点时，保留 AFDP 为 7.748，去掉为 7.965。另一项跨年实验用固定配置，五个年份分别留出，每折跑三个种子。

On the same 3,692 late-2015 test rows, OLS led the shortest training window (RMSE 11.882). The fixed 32-unit Keras MLP led both longer windows (10.221 and 7.843). This motivated the architecture, sensor and penalty comparisons. [Three-window results](../results/keras-course/three_windows.csv)
