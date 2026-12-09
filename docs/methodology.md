# Experimental design · 实验方法

The original window experiment held the last 3,692 rows of 2015 fixed. OLS led through 2013 (11.882 RMSE), while Keras MLP led through 2014 and early 2015 (10.221 and 7.843). Those baselines are [archived here](../results/keras-course/three_windows.csv).

For each of 8, 32, 64 and 64→32 hidden units, train with all nine inputs, without AFDP, without CDP, and without both. Keep α = 0.01. Fit through 2014 and select the pair by early-2015 RMSE. Compare zero and nine positive α values using the same architecture, sensors, seed and scoring block. For the chronological comparison, refit through early 2015 and evaluate late 2015. Separately hold out one whole year and fit on the other four using seeds 276, 277 and 278.

四种网络结构分别测试四种传感器组合。先用 2015 年前半段的验证 RMSE 选结构和传感器，再固定后比较 L2。最后分别用 2015 年后半段和五个完整测试年评分。

| Evaluation | Selected configuration | RMSE |
|---|---|---:|
| Early-2015 validation | 32 hidden units, without AFDP and CDP, α = 0.01 | 7.7682 |
| Early-2015 validation | Same architecture and sensors, α = 0 | 7.8341 |
| Late-2015 test | 32 hidden units, without AFDP and CDP, α = 0.01 | 7.244 |
| Late-2015 test | Same architecture and sensors, α = 0 | 7.288 |
| Five year holdouts × three seeds | 32 hidden units, without AFDP and CDP, α = 0.01 | 7.524 |

The server runs are in [sensor-l2](../results/keras-course/sensor-l2). The chronological block was used in earlier explorations. Whole-year fits include later years when evaluating early years, and these years overlap with the data that informed the configuration.
