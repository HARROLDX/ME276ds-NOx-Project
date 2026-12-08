# Gas Turbine NOₓ Prediction

2026fall-ME276DS · 276ds-group3

[![Open project website](https://img.shields.io/badge/Project_website-Open-175CD3?style=for-the-badge)](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/)
[![Open UCI dataset](https://img.shields.io/badge/UCI_dataset-Open-287A59?style=for-the-badge)](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)

[Final presentation · 7 slides](https://me276ds-group3-nox.xiaharrold2004.chatgpt.site/presentation.html)

We estimate hourly NOₓ concentrations from routine gas turbine readings to help plant operators cross-check emission measurements and investigate unusual readings. The UCI dataset contains 36,733 hourly records from one power plant in northwestern Türkiye.

## Course submission

[Representative notebook](code.ipynb) · [Full experiments](other/full_experiments.ipynb) · [Keras regression code](src/nox_project/keras_regression.py) · [Measured results](results/keras-course)

The Keras model uses the same sensor readings and splits as the original study. On the last 3,692 records of 2015, the eight-unit model without AFDP at α = 0.003 had an RMSE of 7.965 mg/m³. The 32-unit alternative without AFDP or a weight penalty scored 7.009 mg/m³ on those same rows. In a separate comparison, the eight-unit model at α = 0.5 averaged 7.351 mg/m³ over five held-out years and three seeds. Some folds include training years later than the test year.

## Earlier experiments

The following scores are from the original scikit-learn MLP.

1. **Training windows.** We compare linear regression, random forest, gradient boosting, and an MLP on three training windows. The longest window gives the MLP a test RMSE of 8.070 mg/m³.
2. **MLP architecture.** An eight-unit hidden layer leads the four architecture variants with a test RMSE of 7.861 mg/m³.
3. **Feature selection.** Removing air filter differential pressure (AFDP) gives the lowest RMSE among the nine input removals, at 7.799 mg/m³.
4. **Regularization.** With the original seed, L2 strength α = 0.003 reduces RMSE from 7.781 to 7.646 mg/m³. Zero regularization performs slightly better with the two additional seeds.

The cross-year study holds out each whole year in turn. Averaged over five years and three seeds, the eight-unit MLP without AFDP reaches RMSE 6.919 mg/m³ at α = 0.5. Earlier held-out years can have later years in training, and the folds informed model selection. [Cross-year methods and results](docs/methodology.md#cross-year-check--跨年检验)
