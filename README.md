# Gas Turbine NOₓ Prediction

2026fall-ME276DS · 276ds-group3

[![Open project website](https://img.shields.io/badge/Project_website-Open-175CD3?style=for-the-badge)](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/)
[![Open UCI dataset](https://img.shields.io/badge/UCI_dataset-Open-287A59?style=for-the-badge)](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)

[Final presentation · 7 slides](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html)

We estimate hourly NOₓ concentrations from routine gas turbine readings to help plant operators cross-check emission measurements and investigate unusual readings. The UCI dataset contains 36,733 hourly records from one power plant in northwestern Türkiye.

## Course submission

[Representative notebook](code.ipynb) · [Full experiments](other/full_experiments.ipynb) · [Keras regression code](src/nox_project/keras_regression.py) · [Measured results](results/keras-course)

The Keras model uses hourly sensor readings from the five UCI annual files. On the last 3,692 records of 2015, the eight-unit model without AFDP at α = 0.003 had an RMSE of 7.965 mg/m³. The 32-unit alternative without AFDP or a weight penalty scored 7.009 mg/m³ on those same rows. In a separate comparison, the eight-unit model at α = 0.5 averaged 7.351 mg/m³ over five held-out years and three seeds. Some folds include training years later than the test year.

On the same 3,692 late-2015 test rows, OLS led the shortest training window (RMSE 11.882). The fixed 32-unit Keras MLP led both longer windows (10.221 and 7.843). This motivated the architecture, sensor and penalty comparisons. [Three-window results](results/keras-course/three_windows.csv)
