# Final presentation · 期末汇报

[Open the seven-slide presentation](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html) · [打开中文版](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html?lang=zh)

**10 minutes to present, followed by 10–20 minutes of individual questions.** All team members should be ready to explain the full study. Use the seven slides for the talk. Keep the source open in a second window for questions. The speaking cues below leave 30 seconds for handoffs.

**汇报 10 分钟，随后是 10–20 分钟的个人问答。** 每位成员都要能说明整个项目。汇报时用七页网页，问答时切换到已经打开的源代码。下表预留了 30 秒换人或收尾。

**Tuesday, December 15, 2026 · 14:40 · Hearst Field Annex A1.** Open the presentation and the [experiment code](https://github.com/HARROLDX/ME276ds-NOx-Project/blob/main/docs/oral-code.md) before the team is called.

| Page · Time | Speaker | Speaking cue | 中文讲解提示 |
|---|---|---|---|
| 1 · 0:00–1:00 | Rongqian Zhang | An operator sees an unexpected NOₓ reading. Use same-hour sensor data for a second estimate, then investigate a persistent gap. | 从异常排放读数开场。用同一小时的工况估计浓度，若与仪表持续不符，再核查工况和传感器。 |
| 2 · 1:00–2:25 | Rongqian Zhang | Follow the air path through the turbine. Identify the nine inputs, measured NOₓ, CO exclusion, and the single-plant data source. | 沿流程图讲九项输入和实测 NOₓ。CO 保留在原始数据中，但模型只用环境和机组读数。 |
| 3 · 2:25–3:15 | Rongqian Zhang | Introduce the three training windows and common late-2015 test. OLS wins the shortest window at 11.882. | 解释三个训练窗口与统一测试集，最短窗口线性回归第一。 |
| 3 · 3:15–3:40 | Bowen Xie | Bootstrap trees: train 3.102, validation 9.939. | 用训练和验证的差距解释随机森林。 |
| 3 · 3:40–4:05 | Zhuoqun Yang | Each boosting tree fits the residual. Validation RMSE is 8.609. | 梯度提升逐步拟合残差。 |
| 3 · 4:05–4:30 | Jiawei Xia | The 32-unit Keras MLP wins the two longer windows at 10.221 and 7.843. That motivates the following MLP experiments. | MLP 在两个较长窗口领先，因此继续研究其结构、输入与正则化。 |
| 4 · 4:30–5:35 | Jiawei Xia | Fix nine sensors and α=0.01. Two layers (64→32) have the lowest late-2015 RMSE of the four at 7.564. | 四档只改结构，双层在这组记录上领先。 |
| 5 · 5:35–6:45 | Bowen Xie | With eight hidden units, removing AFDP raises RMSE from 7.748 to 7.965. | 保持模型和数据一致，用删列重训衡量传感器的预测贡献。 |
| 6 · 6:45–7:45 | Jiawei Xia | At seed 276, α=0.003 and 0.01 give 7.9647 and 7.9651. The difference is small. | 对比四档惩罚，说明弱惩罚两档的误差接近。 |
| 7 · 7:45–9:30 | Zhuoqun Yang | Late-2015 RMSE is 7.965 or 7.009 depending on configuration. The separate five-year, three-seed mean is 7.351. End with a fresh-period test. | 区分相同后期测试行上的两项结果和留一年均值。2014 年最难，平均 9.644。 |

[Bilingual speaking script and questions · 双语讲稿与问答](https://docs.google.com/presentation/d/1T0Dqq5FU1YMs5B2vm9mZyaoUkysidAEPGrXqKPsbYnI/edit) · [Code for the oral exam · 口试代码](oral-code.md)
