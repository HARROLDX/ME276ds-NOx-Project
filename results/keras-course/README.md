# Keras evaluation tables

The representative notebook uses the five original UCI CSV files. The full notebook refits the reported neural networks with TensorFlow 2.21.0 and Keras 3.15.1.

| File | Evaluation |
| --- | --- |
| [validation_baselines.csv](validation_baselines.csv) | OLS, random forest and gradient boosting trained on 2011–2014 and scored on early 2015. |
| [keras_chronological.csv](keras_chronological.csv) | Eight input sensors (AFDP omitted), eight hidden units, α = 0.003, seed 276. Train through the first half of 2015 and score the remaining 3,692 records. |
| [keras_comparisons.csv](keras_comparisons.csv) | One early-2015 validation fit and eight late-2015 comparison fits. The split, width, omitted sensor and α identify each configuration. |
| [keras_cross_year.csv](keras_cross_year.csv) | Eight inputs, eight hidden units, α = 0.5. Train on four years and score the fifth, once for each of three seeds per year. |

RMSE and MAE are in mg/m³. The five-year result averages the fifteen fold scores with equal weights. It includes dates later than the test period in four folds. Model comparisons used these years during development.
