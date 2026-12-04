# Final presentation · 期末汇报

[Open the seven-slide presentation](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html) · [打开中文版](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html?lang=zh)

**10 minutes to present, followed by 10–20 minutes of individual questions.** All team members should be ready to explain the full study. Use the seven slides for the talk. Keep the source open in a second window for questions. The speaking cues below leave 30 seconds for handoffs.

**汇报 10 分钟，随后是 10–20 分钟的个人问答。** 每位成员都要能说明整个项目。汇报时用七页网页，问答时切换到已经打开的源代码。下表预留了 30 秒换人或收尾。

| Page · Time | Speaking cue | 中文讲解提示 |
|---|---|---|
| 1 · 0:00–0:40 | Introduce the operator’s problem. Can routine sensor readings help investigate an unexpected NOₓ measurement? | 从值班人员的疑问开场：异常排放读数是否与当时工况一致？ |
| 2 · 0:40–2:00 | Follow one hour of measurements along the turbine diagram. Identify the nine inputs, the measured NOₓ target and why CO is excluded. | 沿流程图讲解一小时的九项工况输入和一个实测浓度目标。CO 留在原始数据中，模型只用环境与机组读数。 |
| 3 · 2:00–4:10 | Compare the four models in the original bar chart. Change the training window. Explain RMSE and open the earlier validation comparison to distinguish it from the late-2015 test. | 用原条形图比较四模型，切换训练窗口，解释 RMSE 为什么重视大误差。需要时展开早期验证图，指出验证和测试各用哪段记录。 |
| 4 · 4:10–5:20 | When all nine inputs are available, why choose eight hidden units? Compare the training and test columns as the network gets wider. | 对照训练与测试两列，说明在九输入比较中为什么选 8 个隐藏节点。 |
| 5 · 5:20–6:30 | Explain the one-at-a-time removals. Compare the full-input row with the row that omits filter pressure drop. | 说明逐项移除后都重新训练，对比九输入与去掉 AFDP 的误差。 |
| 6 · 6:30–8:00 | Keeping eight inputs and eight units fixed, explain the L2 comparison. Read the three test metrics for α = 0.003 at seed 276, then check seeds 277 and 278. | 固定八输入和 8 节点，读出种子 276 下 α = 0.003 的三个测试指标，再对照 277 与 278。 |
| 7 · 8:00–9:30 | Compare the final staged model with the earlier 32-unit result. End with a concrete next step: freeze both models, evaluate a fresh period, and check false alarms against maintenance logs. | 比较主线最终方案和旧 32 节点结果。以一个可执行的实验收尾：冻结两种配置，在新时段测试，用检修记录核对误报。 |

**Code to display during questions · 问答时可打开的代码**

- How are the rows split, and where is CO excluded? 如何划分数据并排除 CO？ [data.py](../src/nox_project/data.py)
- Where are the input and target scaled? Which estimators use a random seed? 输入和目标在哪里做标准化？哪些模型受种子影响？ [models.py](../src/nox_project/models.py)
- Which parameters were fixed in the four-model comparison? 四个基础模型使用什么参数？ [fixed_models.json](../configs/fixed_models.json)
- Which main results are reused, and how are extension winners chosen? 哪些结果来自归档，拓展实验怎样选配置？ [train_staged.py](../scripts/train_staged.py)
- Which penalties were checked at additional seeds? 换种子时复检了哪些 L2 值？ [explore_weak_l2.py](../scripts/explore_weak_l2.py)
- How are RMSE, MAE and R² calculated? 三个指标如何计算？ [metrics.py](../src/nox_project/metrics.py)
