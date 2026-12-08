# 当前实验

双语网站：https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/

主实验比较三个训练窗口，最长窗口包含 2011–2014 年及 2015 年前半段的 33,041 条记录。共享测试集是 2015 年后半段的 3,692 条记录。

`scripts/train_staged.py` 复用 `results/staged-s276/` 的主实验结果并重训拓展实验。当前四结构、输入消融与 L2 结果归档于 `results/staged-four-architectures-s276/`。弱 L2 补充实验入口为 `scripts/explore_weak_l2.py`，归档于 `results/weak-l2-s276/`。网站源码位于 `website/`。PDF 单独交付。

期末汇报直接使用 `website/index.html` 的原站七个章节，`website/presentation.js` 负责翻页。原 `website/presentation.html` 链接转向同一页面。十分钟讲解提纲与口试代码路径见 `docs/course_alignment.md`，数据协议、最终指标与归档入口见 `docs/methodology.md`。早期选参验证数据位于 `results/expanded-s276/protocol.json` 的 `selected`，与主实验后期测试集分别展示。

12 月 7 日审阅并纳入 year-comparison 的 8b7b544。时间顺序主实验仍使用后期 3,692 行。跨年检验另列，四模型使用种子 276，四阶段比较使用五折和三个种子；脚本及归档入口见 docs/methodology.md 的跨年检验部分。

12 月 8 日课程包使用 TensorFlow/Keras。主入口 code.ipynb，完整实验 other/full_experiments.ipynb，实测 CSV 在 results/keras-course/。src/nox_project/keras_regression.py 实现网络；fit/predict 继续经标准化 Pipeline 调用。新的跨年脚本只复用 runs/keras/ 下的 Keras 折结果。原 results/ 各历史表保留原框架口径。
