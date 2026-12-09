"""Keras dense regression as an estimator for the existing scaling pipeline."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


class KerasRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(32,), alpha=0.01, learning_rate_init=0.001,
                 random_state=276, max_iter=500, activation="relu"):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.random_state = random_state
        self.max_iter = max_iter
        self.activation = activation

    def fit(self, X, y):
        import tensorflow as tf

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)
        x = np.asarray(X, dtype="float32")
        target = np.asarray(y, dtype="float32").reshape(-1, 1)
        self.n_features_in_ = x.shape[1]
        # 延用 HW5 的 Dense 回归结构。每层有“输入数 × 节点数”个权重，另加每个节点一个偏置。
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(self.n_features_in_,))])
        # 目标函数是标准化目标的 MSE 加 alpha/n_train × ΣW²，每个 Dense 的 bias 不受罚。
        # 同一个 alpha 在两种实现中的损失约定可能不同，模型更换后必须重新测量。
        penalty = tf.keras.regularizers.L2(self.alpha / len(x))
        for width in self.hidden_layer_sizes:
            model.add(tf.keras.layers.Dense(
                width, activation=self.activation, kernel_regularizer=penalty
            ))
        model.add(tf.keras.layers.Dense(1, kernel_regularizer=penalty))
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate_init),
                      loss="mse", metrics=["mae"])
        # 仅看训练 loss 决定何时停止；验证年和留出年的标签都不参与权重更新。
        stop = tf.keras.callbacks.EarlyStopping(monitor="loss", min_delta=0.0001, patience=10,
                                                restore_best_weights=False)
        history = model.fit(x, target, epochs=self.max_iter, batch_size=200, shuffle=True,
                            callbacks=[stop], verbose=0)
        self.model_ = model
        self.n_iter_ = len(history.epoch)
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        x = np.asarray(X, dtype="float32")
        return self.model_(x, training=False).numpy().ravel()
