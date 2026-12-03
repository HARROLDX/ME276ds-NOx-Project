# Final presentation · 期末汇报

[Open the seven-slide presentation](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html) · [打开中文版](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html?lang=zh)

**10 minutes to present, followed by 10–20 minutes of individual questions.** All team members should be ready to explain the full study. Use the seven slides for the talk. Keep the source open in a second window for questions. The speaking cues below leave 30 seconds for handoffs.

**汇报 10 分钟，随后是 10–20 分钟的个人问答。** 每位成员都要能说明整个项目。汇报时用七页网页，问答时切换到已经打开的源代码。下表预留了 30 秒换人或收尾。

| Time | Speaking cue | 中文讲解提示 |
|---|---|---|
| 0:00–1:00 | Start with a shift operator who sees an unusual hourly NOₓ reading. What would they check if the turbine’s sensors suggest a very different value? | 用一个值班场景开头。某小时的 NOₓ 读数异常，模型用同期运行数据给出第二个参考值，帮助操作员决定是否查仪表与运行日志。 |
| 1:00–2:15 | Walk through one row of data. Three signals describe ambient conditions and six describe the machine. The measured NOₓ concentration supplies the target. | 把一行数据讲清楚。三项环境读数加六项运行读数，对应同一小时一个 NOₓ 浓度。原始文件里的 CO 没有进入模型。 |
| 2:15–3:45 | Show the time boundary and count the rows on either side. Explain RMSE in mg/m³ and why a large prediction error matters to someone investigating emissions. | 指出 2015 年数据按记录顺序对半切。RMSE 会放大大的预测误差，MAE 则帮助听众理解平均偏差有多大。 |
| 3:45–5:15 | Compare the four model families. Use the forest to explain why a low training error need not carry over. Explain which period each chart uses. | 用随机森林举例说明，训练误差低不保证后期误差低。指出早期验证与最长窗口的最终测试用的是两段不同记录。 |
| 5:15–7:00 | Follow one decision at a time. Choose a hidden width with all nine inputs, remove one sensor at a time, then vary the weight penalty. | 沿着三步选择讲：先比较隐藏层宽度，再逐项去掉传感器重训，最后调 L2。每次都说明固定了哪些条件。 |
| 7:00–8:30 | Read the three final metrics. Explain how the 8-unit model won the nine-input comparison and why the older 32-unit result still belongs in the table. | 报出最终方案的 RMSE、MAE 和 R²。8 节点赢了九输入比较；拿掉 AFDP、改变 L2 后，旧 32 节点路线得分更低。 |
| 8:30–9:30 | End with the next experiment. Freeze both finalists, score them on a fresh later period and measure how often an operator would be asked to investigate. | 以一个可执行的实验收尾：先固定两个候选模型，再在全新的后期数据上比较，并统计会给运行人员带来多少次复核。 |

**Code to display during questions · 问答时可打开的代码**

- How are the rows split, and where is CO excluded? 如何划分数据并排除 CO？ [data.py](../src/nox_project/data.py)
- Where are the input and target scaled? Which estimators use a random seed? 输入和目标在哪里做标准化？哪些模型受种子影响？ [models.py](../src/nox_project/models.py)
- Which parameters were fixed in the four-model comparison? 四个基础模型使用什么参数？ [fixed_models.json](../configs/fixed_models.json)
- Which main results are reused, and how are extension winners chosen? 哪些结果来自归档，拓展实验怎样选配置？ [train_staged.py](../scripts/train_staged.py)
- Which penalties were checked at additional seeds? 换种子时复检了哪些 L2 值？ [explore_weak_l2.py](../scripts/explore_weak_l2.py)
- How are RMSE, MAE and R² calculated? 三个指标如何计算？ [metrics.py](../src/nox_project/metrics.py)
