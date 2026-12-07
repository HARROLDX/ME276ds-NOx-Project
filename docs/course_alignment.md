# Final presentation · 期末汇报

[Open the seven-slide presentation](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html) · [打开中文版](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html?lang=zh)

**10 minutes to present, followed by 10–20 minutes of individual questions.** All team members should be ready to explain the full study. Use the seven slides for the talk. Keep the source open in a second window for questions. The speaking cues below leave 30 seconds for handoffs.

**汇报 10 分钟，随后是 10–20 分钟的个人问答。** 每位成员都要能说明整个项目。汇报时用七页网页，问答时切换到已经打开的源代码。下表预留了 30 秒换人或收尾。

**Tuesday, December 15, 2026 · 14:40 · Hearst Field Annex A1.** Open the presentation and the [experiment code](https://github.com/HARROLDX/ME276ds-NOx-Project/blob/main/docs/oral-code.md) before the team is called.

| Page · Time | Speaker | Speaking cue | 中文讲解提示 |
|---|---|---|---|
| 1 · 0:00–1:00 | Rongqian Zhang | An operator sees an unexpected NOₓ reading. Use same-hour sensor data for a second estimate, then investigate a persistent gap. | 从异常排放读数开场。用同一小时的工况估计浓度，若与仪表持续不符，再核查工况和传感器。 |
| 2 · 1:00–2:25 | Rongqian Zhang | Follow the air path through the turbine. Identify the nine inputs, measured NOₓ, CO exclusion, and the single-plant data source. | 沿流程图讲九项输入和实测 NOₓ。CO 保留在原始数据中，但模型只用环境和机组读数。 |
| 3 · 2:25–3:15 | Rongqian Zhang | Introduce OLS as the linear baseline. Open earlier train/validation: 2011–14 trained the models, the first half of 2015 validated them. OLS has the lowest validation RMSE (8.190). Explain why RMSE penalizes large misses. | 先讲线性回归。切到早期训练／验证图，说明训练与验证的年份、RMSE 对大误差的惩罚及 OLS 在验证段领先。 |
| 3 · 3:15–3:40 | Bowen Xie | The forest averages trees. Its low training RMSE (3.102) rises to 9.934 on validation. | 解释随机森林如何平均多棵树，再对照训练与验证的误差差距。 |
| 3 · 3:40–4:05 | Zhuoqun Yang | Boosting adds a tree to correct the ensemble’s errors at each step. Its validation RMSE is 8.609. | 梯度提升依次加树来纠正前面模型的误差，验证 RMSE 为 8.609。 |
| 3 · 4:05–4:30 | Jiawei Xia | Switch back to the late-2015 test view. Four models share 3,692 records. MLP leads the longest window (8.070) and the separate five-year baseline comparison (7.895 mean RMSE). | 切回 2015 后半测试图。最长窗口 MLP 领先，再指向留一年均值表，说明两个数字来自不同测试设计。 |
| 4 · 4:30–5:35 | Jiawei Xia | With nine inputs and α = 0.01, compare 8, 32, 64 and 64 → 32 hidden units. Eight units lead on late-2015 test RMSE (7.861). | 依次看训练与测试误差，解释为什么九输入路线继续用 8 节点。 |
| 5 · 5:35–6:45 | Bowen Xie | Refit each one-sensor removal. Dropping AFDP helps the eight-unit model in both evaluations. | 固定 8 节点，说明为什么每去掉一个输入都要重训。去掉 AFDP 后，单时段与留一年平均 RMSE 都下降。 |
| 6 · 6:45–7:45 | Jiawei Xia | L2 discourages large weights. α = 0.003 leads the single-period test at seed 276; zero slightly leads at 277/278. The expanded leave-one-year-out search favors 0.5. | 用 L2 解释大权重受到惩罚。区分原种子、追加种子和按年比较三个结果。 |
| 7 · 7:45–9:30 | Zhuoqun Yang | Read the two single-period rows, then the separate five-year, three-seed result (6.919 RMSE, 5.131 MAE, 0.569 R²). The folds also informed selection. End with a fresh-period test and an operator pilot against maintenance logs. | 报出主线和归档两行对比，再讲另一张表的五年、三种子均值。说明 2014 年最难、这些折也用于选参。最后说如何用新时段和检修记录检验现场价值。 |

**Code to display during questions · 问答时可打开的代码**

- How are the rows split, and where is CO excluded? 如何划分数据并排除 CO？ [data.py](../src/nox_project/data.py)
- Where are the input and target scaled? Which estimators use a random seed? 输入和目标在哪里做标准化？哪些模型受种子影响？ [models.py](../src/nox_project/models.py)
- Which parameters were fixed in the four-model comparison? 四个基础模型使用什么参数？ [fixed_models.json](../configs/fixed_models.json)
- Which main results are reused, and how are extension winners chosen? 哪些结果来自归档，拓展实验怎样选配置？ [train_staged.py](../scripts/train_staged.py)
- Which penalties were checked at additional seeds? 换种子时复检了哪些 L2 值？ [explore_weak_l2.py](../scripts/explore_weak_l2.py)
- How are RMSE, MAE and R² calculated? 三个指标如何计算？ [metrics.py](../src/nox_project/metrics.py)

- How are whole years held out, and how are year/seed averages formed? 如何留出整年并按年份、种子汇总？ [train_leave_one_year_out.py](../scripts/train_leave_one_year_out.py) · [summarize_mlp_optimization.py](../scripts/summarize_mlp_optimization.py)
