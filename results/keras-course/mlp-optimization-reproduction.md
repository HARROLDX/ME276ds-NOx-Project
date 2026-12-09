# MLP 优化实验复现

从仓库根目录运行。归档实验使用 TensorFlow 2.21.0、Keras 3.15.1 和固定种子 276、277、278。Linux 上的训练固定在单个可用 CPU 核上。原始数据和选定配置分别来自 `data/manifest.json`、`configs/fixed_models.json` 和 [Keras 选参归档](sensor-l2/selection.json)。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e .
```

在单独的工作副本中，将下表所列的输出目录移到副本之外，再按表中顺序运行。训练脚本会创建各自的目录，后续脚本依赖前序结果。保留 `sensor-l2/` 等历史归档。下列命令中的 `0` 应为当前进程可用的 CPU 编号。

| 顺序 | 脚本 | 输出目录 |
| --- | --- | --- |
| 1 | `scripts/compare_keras_activations.py` | [activation-comparison](activation-comparison/) |
| 2 | `scripts/compare_keras_backward_features.py` | [backward-feature-selection](backward-feature-selection/) |
| 3 | `scripts/compare_keras_recent_windows.py` | [recent-window-comparison](recent-window-comparison/) |
| 4 | `scripts/evaluate_keras_final_stages.py` | [final-stage-evaluation](final-stage-evaluation/) |
| 5 | `scripts/analyze_keras_residuals.py` | [residual-analysis](residual-analysis/) |
| 6 | `scripts/compare_keras_cross_year_final.py` | [cross-year-final-comparison](cross-year-final-comparison/) |

```bash
taskset -c 0 .venv/bin/python scripts/compare_keras_activations.py
taskset -c 0 .venv/bin/python scripts/compare_keras_backward_features.py
taskset -c 0 .venv/bin/python scripts/compare_keras_recent_windows.py
taskset -c 0 .venv/bin/python scripts/evaluate_keras_final_stages.py
.venv/bin/python scripts/analyze_keras_residuals.py
taskset -c 0 .venv/bin/python scripts/compare_keras_cross_year_final.py
```

残差脚本直接读取第 4 步的逐行预测，生成两张 CSV 和五张图。原始结果可通过各目录的 `report.md` 查看。只复算残差时，可保留所有归档并使用 `--out` 指定一个尚不存在的输出目录。跨年训练若中断，可在同一环境用原命令追加 `--resume`，从已保存的逐次结果继续。
