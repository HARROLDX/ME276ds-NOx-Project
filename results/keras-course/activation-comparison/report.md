# Keras MLP hidden activation comparison

**Tanh had the lowest mean validation RMSE.**

Each fit used 29,349 records from 2011–2014 and was scored on the first 3,692 records of 2015. The final 3,692 records were excluded from fitting and scoring. These results measure performance on the same validation period used to select the archived architecture, inputs, and penalty.

The [archived selection](../sensor-l2/selection.json) specifies AT, AP, AH, GTEP, TIT, TAT, TEY, a hidden architecture of 32, and α = 0.01. The original Keras pipeline fit input and target standardizers on training rows and inverted the target transform before scoring. All activations used Glorot uniform kernels, zero biases, a linear output, and an L2 penalty of α / 29,349 on each Dense kernel. Adam used a learning rate of 0.001, shuffled batches of 200, and at most 500 epochs. Early stopping monitored training loss with min_delta = 0.0001, patience = 10, and restore_best_weights = False.

Fits ran sequentially on CPU with TensorFlow 2.21.0 and Keras 3.15.1. The seed-276 ReLU refit scored 7.8394 mg/m³ on validation. The archived fit scored 7.7682 mg/m³.

RMSE and gaps are in mg/m³. SD is the sample standard deviation across seeds 276, 277, and 278. Improvement is 100 × (ReLU mean − activation mean) / ReLU mean. The gap is validation RMSE minus training RMSE.

| Activation | Training RMSE | Validation RMSE ± SD | Mean gap | Improvement | Seeds beating ReLU |
| --- | ---: | ---: | ---: | ---: | ---: |
| ReLU | 4.9485 | 10.6155 ± 3.1753 | 5.6670 | +0.00% | 0/3 |
| Tanh | 4.9759 | 8.8977 ± 0.3139 | 3.9218 | +16.18% | 2/3 |
| Sigmoid | 5.1387 | 9.3678 ± 0.6472 | 4.2291 | +11.75% | 2/3 |

Tanh showed no consistent improvement across these seeds. Its mean gap changed by -1.7451 mg/m³ and its validation RMSE SD changed by -2.8614 mg/m³ relative to ReLU.
Sigmoid showed no consistent improvement across these seeds. Its mean gap changed by -1.4378 mg/m³ and its validation RMSE SD changed by -2.5281 mg/m³ relative to ReLU.
