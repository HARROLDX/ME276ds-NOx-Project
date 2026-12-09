# Gas Turbine NOₓ Prediction

2026fall-ME276DS · 276ds-group3

[![Open project website](https://img.shields.io/badge/Project_website-Open-175CD3?style=for-the-badge)](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/)
[![Open UCI dataset](https://img.shields.io/badge/UCI_dataset-Open-287A59?style=for-the-badge)](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)

[Final presentation · 7 slides](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html)

We estimate hourly NOₓ concentrations from routine gas turbine readings to help plant operators cross-check emission measurements and investigate unusual readings. The UCI dataset contains 36,733 hourly records from one power plant in northwestern Türkiye.

## Course submission

[Representative notebook](code.ipynb) · [Full experiments](other/full_experiments.ipynb) · [Keras regression code](src/nox_project/keras_regression.py) · [Measured results](results/keras-course)

On the same 3,692 late-2015 test rows, OLS led the shortest window (RMSE 11.882), and the Keras MLP led both longer windows (10.221 and 7.843).

We crossed four architectures with four pressure-sensor sets. Early-2015 validation selected 32 hidden units, without AFDP and CDP, α = 0.01. At that setting the weak penalty achieved 7.7682 RMSE versus 7.8341 for zero. The locked configuration scored 7.244 in late 2015 and averaged 7.524 over 15 year–seed fits. [Experimental design and results](docs/methodology.md)
On the same 3,692 late-2015 test rows, OLS led the shortest window (RMSE 11.882), and the Keras MLP led both longer windows (10.221 and 7.843).

We crossed four architectures with four pressure-sensor sets. Early-2015 validation selected 32 hidden units, without AFDP and CDP, α = 0.01. At that setting the weak penalty achieved 7.7682 RMSE versus 7.8341 for zero. The locked configuration scored 7.244 in late 2015 and averaged 7.524 over 15 year–seed fits. [Experimental design and results](docs/methodology.md)
